export MODEL_NAME="/mnt/DataPart/jianghongda/Models/Diffusion_Transformer/Wan2.2-Fun-5B-Control"
export DATASET_NAME="/mnt/DataPart/jianghongda/dataset/livephoto"
export DATASET_META_NAME="/mnt/DataPart/jianghongda/VideoX-Fun-dev/VideoX-Fun-Control-mask-adapter/datasets/dataset_single.json"
export TOKENIZERS_PARALLELISM=false
NCCL_DEBUG=INFO

accelerate launch --gpu-ids 6,7 --num_processes=2 --mixed_precision="bf16" --main_process_port=29501 scripts/wan2.2_fun/train_control_lora.py \
  --config_path="config/wan2.2/wan_civitai_5b.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --video_sample_stride=2 \
  --video_sample_n_frames=81 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=4 \
  --num_train_epochs=100 \
  --checkpointing_steps=500 \
  --validation_steps=500 \
  --external_validation_dir="/mnt/DataPart/jianghongda/VideoX-Fun-dev/test_data/B007_物_3images" \
  --control_random_mask_prob=0.5 \
  --validation_control_random_mask \
  --validation_n_frames=81 \
  --learning_rate=2e-05 \
  --seed=41 \
  --output_dir="output_dir_wan2.2_fun_control_mask_gt_endpoints_aug" \
  --resume_from_checkpoint="output_dir_wan2.2_fun_control_mask_gt_endpoints/checkpoint-6000.safetensors" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=0.05 \
  --random_hw_adapt \
  --training_with_video_token_length \
  --enable_bucket \
  --uniform_sampling \
  --train_mode="control_ref" \
  --control_ref_image="first_frame" \
  --add_inpaint_info \
  --control_mask_gt_endpoints \
  --boundary_type="full" \
  --rank=64 \
  --network_alpha=32 \
  --target_name="q,k,v,ffn.0,ffn.2" \
  --use_peft_lora \
  --low_vram

