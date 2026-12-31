if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import tqdm
import numpy as np
import pickle
import dill

from sugar_il.common.pytorch_util import dict_apply
from sugar_il.workspace.base_workspace import BaseWorkspace
from sugar_il.policy.generator import Generator
from sugar_il.dataset.base_dataset import BaseLowdimDataset
from sugar_il.env_runner.generator_runner import GeneratorRunner
from sugar_il.common.checkpoint_util import TopKCheckpointManager
from sugar_il.common.json_logger import JsonLogger
from sugar_il.model.diffusion.ema_model import EMAModel
from sugar_il.model.common.lr_scheduler import get_scheduler
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainGeneratorWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        self.model: Generator
        self.model = hydra.utils.instantiate(cfg.policy)

        self.ema_model: Generator = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        self.global_step = 0
        self.epoch = 0

        # do not save optimizer if resume=False
        if not cfg.training.resume:
            self.exclude_keys = ['optimizer']

        if cfg.policy.start_ckpt_path is not None:
            print(f"Starting from checkpoint {cfg.policy.start_ckpt_path}")
            self._load_start_checkpoint_compat(cfg.policy.start_ckpt_path)
            if cfg.training.use_ema:
                self.ema_model = copy.deepcopy(self.model)

    def _load_start_checkpoint_compat(self, ckpt_path: str) -> None:
        """Load `start_ckpt_path`, supporting surgical 54D (`use_proprio=False`) -> 86D (`use_proprio=True`) warm-start."""
        p = pathlib.Path(ckpt_path)
        with p.open('rb') as f:
            payload = torch.load(f, pickle_module=dill, map_location='cpu')
        sd_dict = payload.get('state_dicts', {})
        use_ckpt_ema = bool(payload.get('cfg', {}).get('training', {}).get('use_ema', False)) and ('ema_model' in sd_dict)
        src_sd = copy.deepcopy(sd_dict['ema_model'] if use_ckpt_ema else sd_dict['model'])

        cur_cond_pos = self.model.model.cond_pos_emb
        old_cond_pos = src_sd.get('model.cond_pos_emb')
        has_new_proprio = hasattr(self.model.obs_encoder, 'proprio_state_net') and not any(
            k.startswith('obs_encoder.proprio_state_net.') for k in src_sd
        )
        if has_new_proprio and old_cond_pos is not None and old_cond_pos.shape[1] < cur_cond_pos.shape[1]:
            l_old = int(old_cond_pos.shape[1])
            merged = cur_cond_pos.detach().cpu().clone()
            merged[:, : l_old - 1, :] = old_cond_pos[:, : l_old - 1, :]
            merged[:, -1:, :] = old_cond_pos[:, -1:, :]
            src_sd['model.cond_pos_emb'] = merged
            missing, unexpected = self.model.load_state_dict(src_sd, strict=False)
            bad_missing = [k for k in missing if not k.startswith('obs_encoder.proprio_state_net.')]
            if bad_missing or unexpected:
                raise RuntimeError(
                    f"54D->86D warm-start state_dict mismatch: bad_missing={bad_missing}, unexpected={unexpected}"
                )
            print(
                f"[Generator Warm-Start] Surgically upgraded 54D -> 86D proprio-aware architecture "
                f"(transferred backbone & normalizer; initialized {len(missing)} proprio encoder tensors).",
                flush=True,
            )
        else:
            self.load_payload(payload, exclude_keys=('optimizer',), include_keys=())

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        
        # Set GPU device before initializing accelerator
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        project_config = ProjectConfiguration(
            project_dir=self.output_dir,
            logging_dir=os.path.join(self.output_dir,"tb")
        )
        mp_mode = 'bf16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'fp16'
        accelerator = Accelerator(
            log_with='tensorboard', # wandb
            project_config=project_config,
            mixed_precision=mp_mode,
            device_placement=True
        )

        if accelerator.is_main_process:
            print(f"Using mixed precision: {accelerator.mixed_precision}")
            print(f"Using device: {accelerator.device}")
            print(f"Local rank: {local_rank}")
            if torch.cuda.is_available():
                print(f"CUDA Device: {torch.cuda.get_device_name(local_rank)}")
                print(f"CUDA Capability: {torch.cuda.get_device_capability(local_rank)}")

        # wandb_cfg = OmegaConf.to_container(cfg.logging, resolve=True)
        # wandb_cfg.pop('project')
        # wandb_cfg['mode'] = "offline"
        accelerator.init_trackers(
            project_name=cfg.logging.project,
            # config=OmegaConf.to_container(cfg, resolve=True),
            # init_kwargs={"wandb": wandb_cfg}
        )

        self.model.to(accelerator.device)
        self.optimizer = self.model.get_optimizer(**cfg.optimizer)

        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)
        # configure dataset
        dataset: BaseLowdimDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)

        # compute normalizer on the main process and save to disk (or reuse pre-exported union normalizer)
        normalizer_path = os.path.join(self.output_dir, 'normalizer.pkl')
        if accelerator.is_main_process:
            rbs = getattr(dataset, 'replay_buffers', None)
            cur_total_frames = int(sum(len(rb) for rb in rbs)) if rbs is not None else int(len(dataset))
            has_resume_ckpt = False
            if cfg.training.resume:
                ep_dir = pathlib.Path(self.output_dir) / 'epoch_checkpoints'
                has_resume_ckpt = self.get_checkpoint_path('latest').is_file() or (
                    ep_dir.is_dir() and any(ep_dir.glob('epoch=*.ckpt'))
                )

            need_fit_normalizer = True
            if os.path.isfile(normalizer_path):
                try:
                    with open(normalizer_path, 'rb') as f_norm:
                        existing_norm = pickle.load(f_norm)
                    meta = getattr(existing_norm, '_dataset_meta', None)
                    if (
                        has_resume_ckpt
                        or not isinstance(meta, dict)
                        or meta.get('kind') == 'union'
                        or meta.get('total_frames') in (None, cur_total_frames)
                    ):
                        need_fit_normalizer = False
                        print(f"[Generator] Reusing pre-existing normalizer -> {normalizer_path}", flush=True)
                    else:
                        print(
                            f"[Generator] WARNING: Existing normalizer total_frames={meta.get('total_frames')} "
                            f"!= dataset total_frames={cur_total_frames} on fresh run; re-fitting normalizer.",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[Generator] WARNING: Failed to inspect {normalizer_path} ({exc}); re-fitting.", flush=True)

            if need_fit_normalizer:
                normalizer = dataset.get_normalizer()
                normalizer._dataset_meta = {"kind": "fit", "total_frames": cur_total_frames}
                with open(normalizer_path, 'wb') as f_norm:
                    pickle.dump(normalizer, f_norm)

        # load normalizer on all processes
        accelerator.wait_for_everyone()
        with open(normalizer_path, 'rb') as f_norm:
            normalizer = pickle.load(f_norm)

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # auto-resume from latest checkpoint (or fallback to highest epoch checkpoint) if enabled
        if cfg.training.resume:
            resume_candidates = []
            latest_ckpt_path = self.get_checkpoint_path('latest')
            if latest_ckpt_path.is_file():
                resume_candidates.append(latest_ckpt_path)
            epoch_ckpt_dir = pathlib.Path(self.output_dir) / 'epoch_checkpoints'
            if epoch_ckpt_dir.is_dir():
                numbered_ckpts = []
                for p in epoch_ckpt_dir.glob('epoch=*.ckpt'):
                    ep_str = p.stem.removeprefix('epoch=')
                    if ep_str.isdigit():
                        numbered_ckpts.append((int(ep_str), p))
                numbered_ckpts.sort(key=lambda item: item[0], reverse=True)
                resume_candidates.extend(p for _, p in numbered_ckpts)

            for cand_ckpt in resume_candidates:
                try:
                    self.load_checkpoint(path=cand_ckpt, map_location='cpu')
                    if cand_ckpt.stem.startswith('epoch='):
                        ep_num = int(cand_ckpt.stem.removeprefix('epoch='))
                        if self.epoch == ep_num:
                            self.epoch += 1
                            self.global_step += 1
                    if accelerator.is_main_process:
                        print(
                            f"[Generator] Auto-resumed from {cand_ckpt} "
                            f"(next_epoch={self.epoch}, global_step={self.global_step})",
                            flush=True,
                        )
                    break
                except Exception as exc:
                    if accelerator.is_main_process:
                        print(f"[Generator] WARNING: Skipping unreadable checkpoint '{cand_ckpt}' ({exc})", flush=True)

        if self.global_step > 0:
            for group in self.optimizer.param_groups:
                group.setdefault('initial_lr', cfg.optimizer.lr)

        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step-1
        )

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)

        # configure env
        env_runner: GeneratorRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, GeneratorRunner)

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # accelerator
        train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler = accelerator.prepare(
            train_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler
        )
        device = self.model.device
        if self.ema_model is not None:
            self.ema_model.to(device)

        # save batch for sampling
        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        # training loop
        log_every_n_steps = max(1, int(cfg.training.get('log_every_n_steps', 25)))
        log_path = os.path.join(self.output_dir, 'logs.json.txt')

        class _NullJsonLogger:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

            def log(self, data):
                pass

        logger_ctx = JsonLogger(log_path) if accelerator.is_main_process else _NullJsonLogger()
        with logger_ctx as json_logger:
            while self.epoch < cfg.training.num_epochs:
                cur_epoch = self.epoch
                self.model.train()

                step_log = dict()
                epoch_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
                num_batches = 0
                total_batches = len(train_dataloader)

                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                        leave=False, mininterval=cfg.training.tqdm_interval_sec,
                        disable=not accelerator.is_main_process) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # device transfer
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        # always use the latest batch
                        train_sampling_batch = batch

                        # compute loss
                        raw_loss = self.model(batch, training=True)
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        accelerator.backward(loss)

                        reached_max_steps = (
                            (cfg.training.max_train_steps is not None)
                            and batch_idx >= (cfg.training.max_train_steps - 1)
                        )
                        is_last_batch = (batch_idx == (total_batches - 1)) or reached_max_steps

                        # step optimizer (use `accelerator.clip_grad_norm_` so fp16 GradScaler unscales first)
                        should_step = ((batch_idx + 1) % cfg.training.gradient_accumulate_every == 0) or is_last_batch
                        if should_step:
                            if hasattr(accelerator, 'clip_grad_norm_'):
                                accelerator.clip_grad_norm_(self.model.parameters(), 0.5)
                            else:
                                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                        
                        # update ema
                        if cfg.training.use_ema:
                            ema.step(accelerator.unwrap_model(self.model))

                        # Accumulate on GPU to avoid per-step CUDA sync; only sync every `log_every_n_steps`
                        epoch_loss_sum = epoch_loss_sum + raw_loss.detach().float()
                        num_batches += 1

                        if (batch_idx % log_every_n_steps) == 0 and not is_last_batch:
                            raw_loss_cpu = raw_loss.item()
                            tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                            step_log = {
                                'train_loss': raw_loss_cpu,
                                'global_step': self.global_step,
                                'epoch': self.epoch,
                                'lr': lr_scheduler.get_last_lr()[0]
                            }
                            accelerator.log(step_log, step=self.global_step)
                            json_logger.log(step_log)

                        if not is_last_batch:
                            self.global_step += 1

                        if reached_max_steps:
                            break

                # at the end of each epoch: single GPU->CPU sync for exact epoch mean train_loss
                train_loss = (epoch_loss_sum / max(1, num_batches)).item()
                step_log = {
                    'train_loss': train_loss,
                    'global_step': self.global_step,
                    'epoch': self.epoch,
                    'lr': lr_scheduler.get_last_lr()[0],
                }

                # ========= eval for this epoch ==========
                policy = accelerator.unwrap_model(self.model)
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()

                # run rollout
                if (self.epoch % cfg.training.rollout_every) == 0:
                    runner_log = env_runner.run(policy)
                    # log all
                    step_log.update(runner_log)

                # run validation (also ensure val_loss is computed whenever topk checkpoint needs it)
                is_final_epoch = (cur_epoch == cfg.training.num_epochs - 1)
                need_ckpt = ((cur_epoch % cfg.training.checkpoint_every) == 0) or is_final_epoch
                need_val = ((self.epoch % cfg.training.val_every) == 0) or (
                    need_ckpt and cfg.checkpoint.topk.get('monitor_key') == 'val_loss'
                )
                if need_val and len(val_dataloader) > 0:
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec, 
                                disable=not accelerator.is_main_process) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                loss = self.model(batch, training=False)
                                val_losses.append(loss)
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        
                        if len(val_losses) > 0:
                            # Collect validation losses from all processes
                            val_losses = torch.stack(val_losses)
                            val_losses = accelerator.gather(val_losses)
                            
                            # Calculate mean loss on main process
                            if accelerator.is_main_process:
                                val_loss = torch.mean(val_losses).item()
                                step_log['val_loss'] = val_loss
                elif need_ckpt and cfg.checkpoint.topk.get('monitor_key') == 'val_loss':
                    step_log['val_loss'] = train_loss

                # def log_action_mse(step_log, category, pred_action, gt_action):
                #     B, T, _ = pred_action.shape
                #     pred_action = pred_action.view(B, T, -1)
                #     gt_action = gt_action.view(B, T, -1)
                #     step_log[f'{category}_action_mse_error'] = torch.nn.functional.mse_loss(pred_action, gt_action)
                def log_action_mse(step_log, category, pred_action, gt_action):
                    B, T, D = pred_action.shape
                    overall_mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                    step_log[f'{category}_action_mse_error'] = overall_mse.item()

                    dim_mse = torch.mean((pred_action - gt_action)**2, dim=(0, 1))
                    
                    for i in range(D):
                        step_log[f'{category}_action_mse_dim_{i}'] = dim_mse[i].item()
                # run diffusion sampling on a training batch
                if (self.epoch % cfg.training.sample_every) == 0 and accelerator.is_main_process:
                    with torch.no_grad():
                        def _prepare_obs_for_predict(sample_batch):
                            obs_in = sample_batch['obs']
                            if (
                                getattr(policy, 'use_depth', False)
                                and 'depth_img' not in obs_in
                                and 'geom' in sample_batch
                            ):
                                obs_in = dict(obs_in)
                                obs_in['depth_img'] = policy._synthesize_depth_from_geom(
                                    sample_batch['geom'], training=False
                                )
                            return obs_in

                        # sample trajectory from training set, and evaluate difference
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        gt_action = batch['action']
                        if cfg.training.gen_attn_map:
                            train_sample_attn_maps_dir = os.path.join(self.output_dir, 'train_sample_attn_maps')
                            os.makedirs(train_sample_attn_maps_dir, exist_ok=True)
                            output_path = os.path.join(train_sample_attn_maps_dir, f'{self.epoch}.pkl')
                        else:
                            output_path = None
                        pred_action = policy.predict_action(_prepare_obs_for_predict(batch), output_path)
                        log_action_mse(step_log, 'train', pred_action, gt_action)

                        if len(val_dataloader) > 0:
                            val_sampling_batch = next(iter(val_dataloader))
                            batch = dict_apply(val_sampling_batch, lambda x: x.to(device, non_blocking=True))
                            gt_action = batch['action']
                            if cfg.training.gen_attn_map:
                                val_sample_attn_maps_dir = os.path.join(self.output_dir, 'val_sample_attn_maps')
                                os.makedirs(val_sample_attn_maps_dir, exist_ok=True)
                                output_path = os.path.join(val_sample_attn_maps_dir, f'{self.epoch}.pkl')
                            else:
                                output_path = None
                            pred_action = policy.predict_action(_prepare_obs_for_predict(batch), output_path)
                            log_action_mse(step_log, 'val', pred_action, gt_action)

                        del batch
                        del gt_action
                        del pred_action
                
                # ========= eval end for this epoch ==========
                # end of epoch: log metrics and advance counters BEFORE saving checkpoints so
                # resumed checkpoints always start cleanly at `cur_epoch + 1`.
                accelerator.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

                # checkpoint (periodic + final epoch)
                is_final_epoch = (cur_epoch == cfg.training.num_epochs - 1)
                if ((cur_epoch % cfg.training.checkpoint_every) == 0 or is_final_epoch) and accelerator.is_main_process:
                    model_ddp = self.model
                    self.model = accelerator.unwrap_model(self.model)

                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    metric_dict['epoch'] = cur_epoch

                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)

                    if cfg.checkpoint.save_last_ckpt:
                        latest_target = self.get_checkpoint_path('latest')
                        self.save_checkpoint(
                            log_msg=(
                                f"[Generator] Saved checkpoint -> {latest_target.absolute()} "
                                f"(completed_epoch={cur_epoch}, next_epoch={self.epoch})"
                            )
                        )
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    self.model = model_ddp

                # Save milestone epoch checkpoints (and always at final epoch)
                if ((cur_epoch % 100 == 0) or is_final_epoch) and accelerator.is_main_process:
                    model_ddp = self.model
                    self.model = accelerator.unwrap_model(self.model)
                    save_dir = os.path.join(self.output_dir, 'epoch_checkpoints')
                    os.makedirs(save_dir, exist_ok=True)
                    ep_target = os.path.join(save_dir, f'epoch={cur_epoch}.ckpt')
                    self.save_checkpoint(
                        path=ep_target,
                        log_msg=f"[Generator] Saved checkpoint -> {os.path.abspath(ep_target)} (completed_epoch={cur_epoch})",
                    )
                    self.model = model_ddp

        self.wait_for_checkpoint_save()
        if cfg.training.num_epochs > 0 and accelerator.is_main_process:
            final_ep = cfg.training.num_epochs - 1
            final_ep_ckpt = os.path.join(self.output_dir, 'epoch_checkpoints', f'epoch={final_ep}.ckpt')
            if not os.path.isfile(final_ep_ckpt):
                model_ddp = self.model
                self.model = accelerator.unwrap_model(self.model)
                os.makedirs(os.path.dirname(final_ep_ckpt), exist_ok=True)
                self.save_checkpoint(path=final_ep_ckpt, use_thread=False)
                print(f"[Generator] Saved checkpoint -> {final_ep_ckpt} (completed_epoch={final_ep})", flush=True)
                self.model = model_ddp

        accelerator.wait_for_everyone()
        accelerator.end_training()

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainGeneratorWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
