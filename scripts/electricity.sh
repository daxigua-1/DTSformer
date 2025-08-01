ma_type=ema

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/"$ma_type ]; then
    mkdir ./logs/$ma_type
fi
export CUDA_VISIBLE_DEVICES=6

model_name=DTSformer
seq_len=96

for model_name in DTSformer
do
for pred_len in 96 192 336 720
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/electricity/ \
    --data_path electricity.csv \
    --model_id electricity_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 321 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 256 \
    --d_model 512 \
    --d_core 128 \
    --d_ff 512 \
    --learning_rate 0.005 \
    --lradj 'sigmoid'\
    --ma_type $ma_type  | tee logs/$ma_type/$model_name'_electricity_'$seq_len'_'$pred_len.log
done
done