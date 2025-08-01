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
for pred_len in 96
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTm2.csv \
    --model_id ETTm2_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTm2 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --patch_len 48 \
    --batch_size 2048 \
    --d_model 256 \
    --d_core 256 \
    --d_ff 128 \
    --learning_rate 0.0001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ETTm2_'$seq_len'_'$pred_len.log
done
for pred_len in 192
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTm2.csv \
    --model_id ETTm2_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTm2 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --patch_len 48 \
    --batch_size 2048 \
    --d_model 256 \
    --d_core 256 \
    --d_ff 128 \
    --learning_rate 0.0001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ETTm2_'$seq_len'_'$pred_len.log
done
for pred_len in 336
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTm2.csv \
    --model_id ETTm2_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTm2 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --patch_len 48 \
    --batch_size 2048 \
    --d_model 256 \
    --d_core 256 \
    --d_ff 128 \
    --learning_rate 0.0001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ETTm2_'$seq_len'_'$pred_len.log
done
for pred_len in 720
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTm2.csv \
    --model_id ETTm2_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTm2 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --patch_len 48 \
    --batch_size 2048 \
    --d_model 256 \
    --d_core 256 \
    --d_ff 128 \
    --learning_rate 0.0001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ETTm2_'$seq_len'_'$pred_len.log
done
done