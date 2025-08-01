ma_type=ema

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/"$ma_type ]; then
    mkdir ./logs/$ma_type
fi
export CUDA_VISIBLE_DEVICES=7

model_name=DTSformer
seq_len=96

for model_name in DTSformer
do
for pred_len in 96 192 336 720
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/Solar/ \
    --data_path solar_AL.txt \
    --model_id solar_$pred_len'_'$ma_type \
    --model $model_name \
    --data Solar \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 137 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 512 \
    --d_model 128 \
    --d_core 128 \
    --d_ff 256 \
    --learning_rate 0.005 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_solar_'$seq_len'_'$pred_len.log
done
done