"""VIRST training entrypoint for all three stages (paper Sec. 3.5, Appendix A.2/A.3).

Stage 1 (alignment)            : image-like training on alpha=3 random anchor frames, no propagation.
                                 Trains the ST-Fusion modules, LoRA and the LM head.
Stage 2 (few-image prediction) : same image-like paradigm; additionally unfreezes the VLM projector
                                 and the SAM2 mask decoder / memory modules.
Stage 3 (propagation)          : anchors + their propagation frames are segmented with SAM2 memory
                                 (temporal propagation and occlusion handling).

Launch with the scripts in `scripts/train_stage{1,2,3}.sh`.
"""
import os
import sys
import random
import logging
import traceback
from datetime import datetime
from functools import partial, reduce

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.amp.autocast_mode import autocast
import deepspeed
import transformers
from transformers import AutoTokenizer, AutoConfig
from peft import get_peft_model, LoraConfig, TaskType
from tqdm import tqdm

from model.builder import build_virst, load_checkpoint_virst
from data.hybrid_dataset import HybridDataset
from data.rvos_dataset import RVOSDataset
from data.base_dataset import collate_fn
from utils import conversation as conversation_lib
from utils.argument import ModelArguments, DataArguments, TrainingArguments

torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_math_sdp(True)


# Modules (under `model.model`, except `lm_head`) that are unfrozen on top of LoRA in each stage.
# The LLM, the VLM vision encoder and the SAM2 image encoder are frozen in every stage.
# Note: in stages 1 and 2 every frame is an anchor (no propagation), so the SAM2 memory modules
# receive no gradient even when they are listed here.
STAGE1_MODULES = [
    "seg_prompter",                 # ST-Fusion (second fusion + video tokenizer)
    "initial_seg_fusion_module",    # Initial ST-Fusion (only if --initial_seg_fusion True)
    "lm_head",
    "occ_predictor",
]
STAGE2_MODULES = STAGE1_MODULES + [
    "mm_projector",
    "seg_model.sam_mask_decoder",
    "seg_model.memory_attention",
    "seg_model.memory_encoder",
    "seg_model.obj_ptr_proj",
    "seg_model.obj_ptr_tpos_proj",
]
TUNABLE_MODULES = {1: STAGE1_MODULES, 2: STAGE2_MODULES, 3: STAGE2_MODULES}


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dataset_builder(tokenizer, data_args, training_args):
    """Training mixture used for the paper (Appendix A.2, "Dataset ratio")."""
    return HybridDataset(
        tokenizer=tokenizer,
        data_args=data_args,
        samples_per_epoch=training_args.steps_per_epoch,
        num_classes_per_sample=training_args.num_classes_per_sample,
        dataset="sem_seg||refer_seg||reason_seg||rvos||video_vqa",
        sample_rate=[4, 3, 1, 12, 1],
        sem_seg_data="ade20k||cocostuff||pascal_part||paco_lvis||mapillary",
        refer_seg_data="refclef||refcoco||refcoco+||refcocog",
        reason_seg_data="ReasonSeg|train",
        rvos_seg_data="refytvos_train||mevis_train||davis17_train||revos_train||lvvis_train",
        rvos_sample_ratio="4000||15000||300||3000||3000",
        video_sample_policy="flex",
        num_frames_sample_range="8,8",
        explanatory=0.1,
        train=True,
    )


def eval_dataset_builder(tokenizer, data_args, training_args, rank, world_size, dataset, length):
    val_dataset = RVOSDataset(
        tokenizer=tokenizer,
        data_args=data_args,
        samples_per_epoch=training_args.steps_per_epoch,
        num_frames_sample_range="8,8",
        rvos_seg_data=dataset,
        rvos_sample_policy="flex",
        train=False,
    )

    total_len = min(length, len(val_dataset))
    start = total_len * rank // world_size
    end = total_len * (rank + 1) // world_size
    indices = list(range(start, end))
    random.shuffle(indices)

    val_loader = DataLoader(
        torch.utils.data.Subset(val_dataset, indices),
        batch_size=1,
        collate_fn=partial(collate_fn, tokenizer=tokenizer),
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
    )
    return val_dataset, val_loader


def move_to_device(batch, device):
    """Recursively move tensors in batch to the given device."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    elif isinstance(batch, list):
        return [move_to_device(item, device) for item in batch]
    elif isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    return batch


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def shared_timestamp():
    """Timestamp generated on rank 0 and broadcast so all ranks share one run name."""
    obj = [datetime.now().strftime("%y%m%d%H%M") if is_main_process() else None]
    if dist.is_initialized():
        dist.broadcast_object_list(obj, src=0)
    return obj[0]


def decode_query(input_ids, tokenizer):
    query_sentences = []
    for query_sentence in input_ids:
        query_sentence = query_sentence[query_sentence != -200]
        query_sentences.append(tokenizer.decode(query_sentence, skip_special_tokens=False))
    return query_sentences


def main():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.stage not in TUNABLE_MODULES:
        raise ValueError(f"--stage must be 1, 2 or 3, got {training_args.stage}")
    if training_args.stage > 1 and not training_args.model_checkpoint:
        raise ValueError(f"Stage {training_args.stage} must start from the previous stage: pass --model_checkpoint")

    # Stage 3 segments anchors + propagation frames with SAM2 memory; stages 1/2 segment anchors only.
    model_args.use_cond_frames = training_args.stage == 3

    deepspeed.init_distributed()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    set_seed(42 + rank)

    timestamp = shared_timestamp()
    run_name = f"{training_args.wandb_train_name or f'stage{training_args.stage}'}_{timestamp}"
    output_root = training_args.output_dir
    log_dir = os.path.join(output_root, "logs", run_name)
    ckpt_dir = os.path.join(output_root, "checkpoints", run_name)
    vis_dir = os.path.join(output_root, "visualizations", run_name)
    os.makedirs(log_dir, exist_ok=True)

    logging.basicConfig(
        filename=f"{log_dir}/{rank}.txt",
        filemode="w",
        level=logging.INFO,
        format="%(message)s",
    )
    logging.info(f"stage: {training_args.stage}, use_cond_frames: {model_args.use_cond_frames}")
    logging.info(f"model_args: {model_args}")
    logging.info(f"data_args: {data_args}")

    use_wandb = training_args.wandb and is_main_process()
    wandb = None
    if use_wandb:
        import wandb  # optional dependency: pip install wandb
        wandb.init(project="virst-training", name=run_name, config=vars(training_args))

    config = AutoConfig.from_pretrained("model", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
    )
    conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]

    # [SEG] is the spatio-temporal ([ST]) token of the paper
    tokenizer.add_tokens(["[SEG]"])
    seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    model = build_virst(config, model_args=model_args, seg_token_idx=seg_token_idx)
    model.resize_token_embeddings(len(tokenizer))
    logging.info(f"[SEG] token is added {seg_token_idx} {tokenizer.convert_ids_to_tokens(seg_token_idx)}")

    model.config.max_num_pixels = data_args.max_num_pixels
    model.config.frame_grid_pinpoints = data_args.frame_grid_pinpoints
    model.config.image_grid_pinpoints = data_args.image_grid_pinpoints
    model.config.image_crop_resolution = data_args.image_crop_resolution
    model.config.image_split_resolution = data_args.image_split_resolution
    model.config.image_aspect_ratio = data_args.image_aspect_ratio
    model.config.frame_aspect_ratio = data_args.frame_aspect_ratio
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    model.config.mm_newline_position = model_args.mm_newline_position
    model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_projector_lr = training_args.mm_projector_lr
    model.config.mm_vision_tower_lr = training_args.mm_vision_tower_lr
    training_args.use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    vision_tower = model.get_vision_tower()
    data_args.image_processor = vision_tower.image_processor
    data_args.is_multimodal = True

    train_dataset = dataset_builder(tokenizer=tokenizer, data_args=data_args, training_args=training_args)

    eval_loaders = {}
    for name in [n.strip() for n in training_args.valid_datasets.split(",") if n.strip()]:
        _, eval_loaders[name] = eval_dataset_builder(
            tokenizer=tokenizer,
            data_args=data_args,
            training_args=training_args,
            rank=rank,
            world_size=world_size,
            dataset=name,
            length=training_args.valid_samples_per_rank * world_size,
        )

    # LoRA on the LLM linear layers (the SAM2 branch is excluded)
    target_modules_suffix = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    target_modules = [
        name for name, _ in model.named_modules()
        if any(name.endswith(s) for s in target_modules_suffix) and "layers" in name and "seg_model" not in name
    ]
    lora_config = LoraConfig(
        r=training_args.lora_r,
        lora_alpha=training_args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=training_args.lora_dropout,
        bias=training_args.lora_bias,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.to(torch.bfloat16)

    if training_args.model_checkpoint:
        model = load_checkpoint_virst(model, training_args.model_checkpoint)

    to_tune = [
        m for m in TUNABLE_MODULES[training_args.stage]
        if m != "initial_seg_fusion_module" or model_args.initial_seg_fusion
    ]
    for path in to_tune:
        full_path = ("base_model.model." if path == "lm_head" else "base_model.model.model.") + path
        try:
            module = reduce(getattr, full_path.split("."), model)
        except AttributeError:
            logging.info(f"[SKIP] module not found: {path}, full_path: {full_path}")
            continue
        for p in module.parameters():
            p.requires_grad = True
        logging.info(f"[TUNE] module enabled: {path}")

    # NOTE on the schedule: DeepSpeed steps the scheduler once per optimizer step
    # (every `gradient_accumulation_steps` micro-batches), while `total_num_steps` below counts samples.
    # The decay is therefore negligible and the LR stays ~constant after warmup. This matches the
    # schedule used for the paper; do not "fix" it if you want to reproduce the released checkpoints.
    ds_config = {
        "fp16": {"enabled": False},
        "bf16": {"enabled": True},
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": training_args.learning_rate,
                "weight_decay": training_args.weight_decay,
                "betas": (0.9, 0.95),
                "eps": 1e-6,
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": training_args.num_train_epochs * training_args.steps_per_epoch,
                "warmup_min_lr": 0,
                "warmup_max_lr": training_args.learning_rate,
                "warmup_num_steps": training_args.warmup_steps,
                "warmup_type": "linear",
            },
        },
        "zero_optimization": {
            "stage": 2,
            "ignore_unused_parameters": True,
        },
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "gradient_clipping": training_args.max_grad_norm,
        "train_micro_batch_size_per_gpu": training_args.batch_size_per_device,
        "wall_clock_breakdown": False,
    }
    logging.info(f"ds_config: {ds_config}")

    model, optimizer, train_loader, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        training_data=train_dataset,
        collate_fn=partial(collate_fn, tokenizer=tokenizer),
        config=ds_config,
    )

    # some SAM2 modules only work in float32
    for path in ["base_model.model.model.seg_model.sam_prompt_encoder"]:
        reduce(getattr, path.split("."), model).to(torch.float32)

    trainable, total = 0, 0
    for name, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
            logging.info(f"[TUNE]   {name} {tuple(param.shape)} dtype: {param.dtype}")
        else:
            logging.info(f"[FROZEN] {name} {tuple(param.shape)} dtype: {param.dtype}")
    logging.info(f"Trainable params: {trainable}/{total} ({100 * trainable / total:.2f}%)")
    logging.info(f"[Rank {rank}] len(train_dataset) = {len(train_dataset)}")

    global_step = 0
    dataset_names = ["sem_seg", "refer_seg", "reason_seg", "rvos", "video_vqa"]
    loss_keys = ["ce_loss", "iou_loss", "occ_loss", "mask_loss", "mask_bce_loss", "mask_dice_loss"]

    for epoch in tqdm(range(training_args.num_train_epochs), desc="Epoch", position=0, file=sys.stderr):
        model.train()
        running = {k: 0.0 for k in loss_keys}
        running_loss_ds = {name: 0.0 for name in dataset_names}
        running_count_ds = {name: 0 for name in dataset_names}

        step_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Step (Epoch {epoch + 1})",
                        position=1, leave=False, file=sys.stderr)
        for step, batch in step_bar:
            device = next(model.parameters()).device
            error_flag = torch.zeros(1, device=device)
            global_step += 1
            logging.info(f"-----------step: {step}--------------")
            try:
                batch = move_to_device(batch, device)
                dataset_name = batch["dataset_name"][0]  # one dataset type per batch
                logging.info(f"dataset_name: {dataset_name}")

                with autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_masks"],
                        images_clip=batch["images_clip"],
                        images_sam=batch["images_sam"],      # [B, T, C, H, W]
                        image_ids=batch["image_ids"],
                        labels=batch["labels"],
                        modalities=batch["modalities"],
                        gt_masks=batch["masks_list"],        # [conv, T_seg, O, H, W]
                        generation=False,
                        use_cond_frames=model_args.use_cond_frames,
                    )
                    loss = outputs["loss"]
                    logging.info(f"loss: {loss.item()}, " + ", ".join(f"{k}: {outputs[k].item()}" for k in loss_keys))

            except Exception as e:
                error_flag[0] = 1
                logging.warning(f"[ERROR]: {e}")
                logging.warning(traceback.format_exc())

            # skip the step on every rank if any rank failed
            dist.all_reduce(error_flag, op=dist.ReduceOp.SUM)
            if error_flag.item() > 0:
                torch.cuda.empty_cache()
                logging.info("[ERROR] Skipping step due to error")
                continue

            model.backward(loss)
            model.step()

            for k in loss_keys:
                running[k] += outputs[k].item()
            running_loss_ds[dataset_name] += loss.item()
            running_count_ds[dataset_name] += 1
            if use_wandb:
                wandb.log({"train/loss": loss.item()}, step=global_step)

            if (step + 1) % training_args.logging_steps == 0:
                ds_log_dict = {}
                for name in dataset_names:
                    if running_count_ds[name] > 0:
                        ds_log_dict[f"train/{name}_ds_loss"] = running_loss_ds[name] / running_count_ds[name]
                        running_loss_ds[name] = 0.0
                        running_count_ds[name] = 0
                log_dict = {f"train/{k}": v / training_args.logging_steps for k, v in running.items()}
                log_dict["train/lr"] = optimizer.param_groups[0]["lr"]
                log_dict.update(ds_log_dict)
                logging.info(f"[Epoch {epoch + 1}] step {step + 1}/{len(train_loader)} {log_dict}")
                if use_wandb:
                    wandb.log(log_dict, step=global_step)
                running = {k: 0.0 for k in loss_keys}

                if training_args.save_visualizations and is_main_process() and batch["images_sam"] is not None:
                    try:
                        query_sentences = decode_query(batch["input_ids"], tokenizer)
                        query_sentences.append(f"loss: {loss.item()}")
                        query_sentences.append(f"dataset: {dataset_name}")
                        query_sentences.append(f"question: {batch['questions']}")
                        query_sentences.append(f"keyframe_indices: {outputs['keyframe_indices']}")
                        images_sam_vis = batch["images_sam"][
                            torch.tensor(batch["image_ids"], device=batch["images_sam"].device)
                        ].transpose(0, 1)  # (T, num_conv, C, H, W)
                        save_entire_batch_overlays(
                            pred_mask_list=outputs["pred_mask"],
                            gt_masks=batch["masks_list"],
                            image_tensor_batch=images_sam_vis,
                            outputs=outputs,
                            save_dir_root=f"{vis_dir}_train",
                            epoch=epoch,
                            tag=f"{step}",
                            points=query_sentences,
                            keyframe_only=True,
                        )
                    except Exception as e:
                        logging.warning(f"[ERROR] visualization failed: {type(e).__name__}: {e}")

        # validation (loss only)
        if eval_loaders and epoch % training_args.valid_epochs == 0:
            logging.info(f"Start validation... {epoch}")
            model.eval()
            with torch.no_grad():
                for val_name, val_loader in eval_loaders.items():
                    total_loss = 0.0
                    for step, batch in enumerate(tqdm(val_loader, leave=False, position=1, file=sys.stderr,
                                                      desc=f"[{val_name}] Valid")):
                        try:
                            batch = move_to_device(batch, next(model.parameters()).device)
                            with autocast(device_type="cuda", dtype=torch.bfloat16):
                                outputs = model(
                                    input_ids=batch["input_ids"],
                                    attention_mask=batch["attention_masks"],
                                    images_clip=batch["images_clip"],
                                    images_sam=batch["images_sam"],
                                    image_ids=batch["image_ids"],
                                    labels=batch["labels"],
                                    modalities=batch["modalities"],
                                    gt_masks=batch["masks_list"],
                                    generation=False,
                                    use_cond_frames=model_args.use_cond_frames,
                                )
                            total_loss += outputs["loss"].item()

                            if training_args.save_visualizations:
                                query_sentences = decode_query(batch["input_ids"], tokenizer)
                                query_sentences.append(f"loss: {outputs['loss'].item()}")
                                query_sentences.append(f"dataset: {val_name}")
                                query_sentences.append(f"question: {batch['questions']}")
                                query_sentences.append(f"keyframe_indices: {outputs['keyframe_indices']}")
                                save_entire_batch_overlays(
                                    pred_mask_list=outputs["pred_mask"],
                                    gt_masks=batch["masks_list"],
                                    image_tensor_batch=batch["images_sam"].transpose(0, 1),
                                    outputs=outputs,
                                    save_dir_root=f"{vis_dir}_valid",
                                    epoch=epoch,
                                    tag=f"{val_name}_{step}_{rank}",
                                    points=query_sentences,
                                    keyframe_only=True,
                                )
                        except Exception as e:
                            logging.warning(f"[ERROR] validation step failed: {type(e).__name__}: {e}")

                    val_dict = {f"val/{val_name}_loss": total_loss / max(len(val_loader), 1)}
                    logging.info(val_dict)
                    if use_wandb:
                        wandb.log(val_dict, step=global_step)

        last_epoch = epoch + 1 == training_args.num_train_epochs
        if is_main_process() and (last_epoch or (epoch % training_args.save_epochs == 0 and epoch != 0)):
            os.makedirs(ckpt_dir, exist_ok=True)
            # Checkpoints are named by the 0-based epoch index; load them with --model_checkpoint.
            torch.save(
                {"epoch": epoch, "stage": training_args.stage, "model_state_dict": model.module.state_dict()},
                f"{ckpt_dir}/epoch{epoch}.pth",
            )
            logging.info(f"Saved checkpoint: {ckpt_dir}/epoch{epoch}.pth")

    if use_wandb:
        wandb.finish()


def save_overlay_viz(
    pred_mask,
    image_tensor,
    gt_mask=None,
    save_dir="overlay_outputs",
    k_idx=0,
    conv_id=0,
    tag=None,
    only_gt=False,
    contour_each_obj=True,
):
    """
    - Original image with GT contour  => imageGT_{tag}_{conv_id}_{k_idx}.png
    - Per-object colored prediction    => predColor_{tag}_{conv_id}_{k_idx}.png

    pred_mask   : (O,H,W) or (H,W), logits/probs
    image_tensor: (C,H,W), normalized
    gt_mask     : (O,H,W) or (H,W), binary/prob
    """
    import re
    import matplotlib.pyplot as plt
    from matplotlib import cm

    os.makedirs(save_dir, exist_ok=True)
    tag = re.sub(r'[\\/]', '_', (tag or "")[:150])

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    img = image_tensor.to(torch.float32).detach().cpu().permute(1, 2, 0).numpy()
    img = np.clip(img * std + mean, 0, 1)

    if pred_mask.ndim == 2:
        pred_mask = pred_mask.unsqueeze(0)
    pm = pred_mask.detach().cpu().float().numpy()
    O = pm.shape[0]
    prob = 1.0 / (1.0 + np.exp(-pm)) if (pm.max() > 1.0 or pm.min() < 0.0) else np.clip(pm, 0.0, 1.0)

    gt_union = None
    if gt_mask is not None:
        gtm = gt_mask.detach().cpu().float().numpy()
        if gtm.max() > 1.0 or gtm.min() < 0.0:
            gtm = 1.0 / (1.0 + np.exp(-gtm))
        gt_union = ((gtm.max(axis=0) if gtm.ndim == 3 else gtm) > 0.5).astype(np.float32)

    if not only_gt:
        plt.imsave(os.path.join(save_dir, f"mask_{tag}_{conv_id}_{k_idx}.png"),
                   prob.max(axis=0).astype(np.float32), cmap="gray", vmin=0, vmax=1)

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    if gt_union is not None:
        plt.contour(gt_union, levels=[0.5], colors="lime", linewidths=1.5)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"imageGT_{tag}_{conv_id}_{k_idx}.png"), dpi=150)
    plt.close()

    obj_colors = cm.get_cmap('tab20', 20)(np.arange(O) % 20)[:, :3]
    canvas = np.zeros((prob.shape[1], prob.shape[2], 3), dtype=np.float32)
    for o in range(O):
        v = prob[o].astype(np.float32)
        if v.max() > 1e-6:
            canvas += v[..., None] * obj_colors[o][None, None, :]
    plt.imsave(os.path.join(save_dir, f"predColor_{tag}_{conv_id}_{k_idx}.png"), np.clip(canvas, 0.0, 1.0))


def save_entire_batch_overlays(
    pred_mask_list,
    gt_masks,
    image_tensor_batch,
    outputs,
    save_dir_root,
    epoch,
    tag,
    points=None,
    only_gt=False,
    contour_each_obj=True,
    keyframe_only=True,
):
    """
    Save overlays for every (conv_id, frame) in the batch.

      pred_mask_list     : list len B; each = Tensor[K, O, H, W]
      gt_masks           : list len B; each = Tensor[K, O, H, W] or Tensor[T_total, O, H, W]
      image_tensor_batch : Tensor[T_total, B, C, H, W]
      outputs            : model outputs containing "keyframe_indices"
    """
    subdir = f"epoch{epoch:03d}" + (f"/{tag}" if tag else "")
    save_dir = os.path.join(save_dir_root, subdir)
    os.makedirs(save_dir, exist_ok=True)

    if isinstance(points, (list, tuple)) and all(isinstance(p, str) for p in points):
        with open(os.path.join(save_dir, "query.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(points) + "\n")

    T_total = image_tensor_batch.shape[0]
    for conv_id in range(len(pred_mask_list)):
        gt_block = gt_masks[conv_id]
        index_by_frame_idx = gt_block.shape[0] == T_total
        frames = enumerate(outputs["keyframe_indices"][conv_id]) if keyframe_only else enumerate(range(T_total))
        for k_idx, frame_idx in frames:
            gt_mask = gt_block[frame_idx] if index_by_frame_idx else gt_block[k_idx]
            save_overlay_viz(
                pred_mask=pred_mask_list[conv_id][k_idx],
                image_tensor=image_tensor_batch[frame_idx, conv_id],
                gt_mask=gt_mask.float(),
                save_dir=save_dir,
                k_idx=k_idx,
                conv_id=conv_id,
                tag=tag,
                only_gt=only_gt,
                contour_each_obj=contour_each_obj,
            )


if __name__ == '__main__':
    main()
