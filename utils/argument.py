from dataclasses import dataclass, field

from typing import Optional

import transformers

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    videochat_checkpoint: Optional[str] = field(
        default="checkpoints/videochat",
        metadata={"help": "Local VideoChat-Flash-Qwen2-7B_res448 checkpoint directory."},
    )
    sam2_checkpoint: Optional[str] = field(
        default="checkpoints/sam2.1_hiera_large.pt",
        metadata={"help": "Local SAM2.1 Hiera Large checkpoint file."},
    )
    model_class_name: Optional[str] = field(default=None, metadata={"help": "Used to init model class, format is XXXXForCausalLM. e.g. currently XXXX is chosen from LlavaLlama, LlavaMixtral, LlavaMistral, Llama"})
    tokenizer: Optional[str] = field(default = "model/videochat")

    mm_tunable_parts: Optional[str] = field(
        default=None, metadata={"help": 'Could be "mm_mlp_adapter", "mm_vision_resampler", "mm_vision_tower,mm_mlp_adapter,mm_language_model", "mm_vision_tower,mm_mlp_adapter,mm_language_model", "mm_mlp_adapter,mm_language_model"'}
    )
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    tune_mm_vision_resampler: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    vision_tower_pretrained: Optional[str] = field(default=None)  # default to the last layer
    vision_encode_type: Optional[str] = field(default="image")

    unfreeze_mm_vision_tower: bool = field(default=False)
    unfreeze_language_model: bool = field(default=False)
    mm_vision_select_layer: Optional[int] = field(default=-1)  # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="linear")
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default="flat")
    mm_vision_select_feature: Optional[str] = field(default="patch")
    mm_resampler_type: Optional[str] = field(default=None)
    mm_mask_drop_mode: str = field(default="fixed")
    mm_mask_drop_skip_percentage: float = field(default=0.0)
    mm_mask_drop_ratio: float = field(default=0.25)
    mm_mask_drop_ratio_upper: Optional[float] = field(default=None)
    mm_mask_drop_ratio_lower: Optional[float] = field(default=None)
    mm_spatial_pool_stride: Optional[int] = field(default=None)
    mm_spatial_pool_mode: str = field(default="bilinear")
    mm_spatial_pool_out_channels: Optional[int] = field(default=None)

    mm_num_compress_latents: Optional[int] = field(default=128)
    mm_num_compress_query_type: Optional[str] = field(default='learnable')
    mm_pos_num_frames: Optional[int] = field(default=8)
    mm_close_init: Optional[bool] = field(default=False)
    min_slow_num_frames: Optional[int] = field(default=4)
    
    mm_perceiver_depth: Optional[int] = field(default=3)
    mm_perceiver_latents: Optional[int] = field(default=32)
    mm_perceiver_ff_mult: Optional[float] = field(default=4)
    mm_perceiver_pretrained: Optional[str] = field(default=None)
    mm_qformer_depth: Optional[int] = field(default=3)
    mm_qformer_latents: Optional[int] = field(default=32)
    mm_qformer_pretrained: Optional[str] = field(default=None)

    rope_scaling_factor: Optional[float] = field(default=None)
    rope_scaling_type: Optional[str] = field(default=None)

    s2: Optional[bool] = field(default=False)
    s2_scales: Optional[str] = field(default="336,672,1008")

    use_pos_skipping: Optional[bool] = field(default=False)
    pos_skipping_range: Optional[int] = field(default=4096)


    mm_newline_position: Optional[str] = field(default="one_token")

    mm_local_num_frames: Optional[int] = field(default=-1)
    mm_llm_compress: Optional[bool] = field(default=False)

    llm_compress_type: Optional[str] = field(default="attention") 
    llm_compress_layer_list: Optional[str] = field(default="8,16,24")
    llm_image_token_ratio_list: Optional[str] = field(default="1.0,0.5,0.25,0.125")

    ce_loss_weight: float = field(default=1.0)
    iou_loss_weight: float = field(default=0.05)
    occ_loss_weight: float = field(default=0.05)
    bce_loss_weight: float = field(default=2.0)
    dice_loss_weight: float = field(default=0.5)

    num_seg_keyframes: int = 3

    initial_seg_fusion: bool = field(default=False)
    use_cond_frames: bool = field(default=False)
    keyframe_scheme: str = field(default="random")
    use_seg_prompter: bool = field(default=True)

    max_cond_frames_in_attn: int = field(default=3)
    max_uncond_frames_in_mem: int = field(default=7)
    
    eval_keyframe_scheme: str = field(default="uniform")


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data, in llava's instruction.json format. Supporting multiple json files via /path/to/{a,b,c}.json"})
    lazy_preprocess: bool = False
    is_multimodal: bool = True
    early_mix_text: bool = False
    image_aspect_ratio: str = "square"
    image_grid_pinpoints: Optional[str] = field(default=None)
    image_crop_resolution: Optional[int] = field(default=None)
    image_split_resolution: Optional[int] = field(default=None)

    frame_aspect_ratio: str = "square"
    frame_grid_pinpoints: Optional[str] = field(default=None)
    max_num_pixels: int = 14745600000 #  384*384*100000  

    frames_upbound: Optional[int] = field(default=8)
    frames_lowbound: Optional[int] = field(default=1)
    time_msg: Optional[str] = field(default=None)
    local_num_frames: Optional[int] = field(default=8)
    sample_type: Optional[str] = field(default='middle')

    seg_token_num: int = 10
    seg_image_length: int = 8
    seg_image_size: int = 1024
    rvos_root: Optional[str] = field(default=None)

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    model_checkpoint: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    freeze_mm_vision_resampler: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=4096,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    double_quant: bool = field(default=True, metadata={"help": "Compress the quantization statistics through double quantization."})
    quant_type: str = field(default="nf4", metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."})
    bits: int = field(default=16, metadata={"help": "How many bits to use."})
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    mm_vision_tower_lr: Optional[float] = None
    group_by_varlen: bool = field(default=False)
    group_by_modality_length: bool = field(default=False)
    group_by_modality_length_auto: bool = field(default=False)
    auto_find_batch_size: bool = field(default=False)
    gradient_checkpointing: bool = field(default=True)
    verbose_logging: bool = field(default=True)
    attn_implementation: str = field(default="sdpa", metadata={"help": "Use transformers attention implementation."})
    num_train_epochs: int = 64
    batch_size_per_device: int = 16
    learning_rate: float = 1e-5
    steps_per_epoch: int = 1500
    num_classes_per_sample: int = 3
    logging_steps: int = 30
    valid_epochs: int = 5
    wandb: bool = True
    wandb_train_name: str = None
    debug: bool = False 
    dataset: str = field(default='refytvos')
    split: str = field(default='val')
    eval_output_root: str = field(default="./eval_results")
    eval_log_root: Optional[str] = field(default=None)

    # ---- VIRST training (train.py) ----
    stage: int = field(
        default=1,
        metadata={"help": "Training stage (paper Sec. 3.5): 1 = alignment, 2 = few-image prediction, 3 = propagation."},
    )
    # Defaults below are the values used for the paper (Appendix A.2).
    weight_decay: float = field(default=0.01)
    gradient_accumulation_steps: int = field(default=16)
    max_grad_norm: float = field(default=0.5)
    warmup_steps: int = field(default=100)
    save_epochs: int = field(default=20, metadata={"help": "Save a checkpoint every N epochs (and at the last epoch)."})
    valid_datasets: str = field(
        default="mevis_valid,revos_valid",
        metadata={"help": "Comma-separated RVOS splits for the periodic validation loss. Empty string disables validation."},
    )
    valid_samples_per_rank: int = field(default=30)
    save_visualizations: bool = field(default=False, metadata={"help": "Dump mask overlays for train/valid samples."})
