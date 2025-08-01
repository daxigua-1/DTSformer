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
    --data_path ETTh1.csv \
    --model_id ETTh1_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --patch_len 32 \
    --batch_size 2048 \
    --d_model 128 \
    --d_core 128 \
    --d_ff 256 \
    --dropout 0.1 \
    --learning_rate 0.0005 \
    --lradj 'sigmoid'\
    --ma_type $ma_type  | tee logs/$ma_type/$model_name'_ETTh1_'$seq_len'_'$pred_len.log
done
for pred_len in 192
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTh1.csv \
    --model_id ETTh1_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --heads 1 \
    --patch_len 32 \
    --batch_size 2048 \
    --decomp_kernel 3 7 17 49 \
    --d_model 256 \
    --d_core 256 \
    --d_ff 256 \
    --dropout 0.1 \
    --learning_rate 0.0005 \
    --lradj 'sigmoid'\
    --ma_type $ma_type  | tee logs/$ma_type/$model_name'_ETTh1_'$seq_len'_'$pred_len.log
done
for pred_len in 336
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTh1.csv \
    --model_id ETTh1_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 2048 \
    --decomp_kernel 3 7 17 49 \
    --d_model 32 \
    --d_core 32 \
    --d_ff 32 \
    --dropout 0.1 \
    --learning_rate 0.0005 \
    --lradj 'sigmoid'\
    --ma_type $ma_type  | tee logs/$ma_type/$model_name'_ETTh1_'$seq_len'_'$pred_len.log
done
for pred_len in 720
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path ETTh1.csv \
    --model_id ETTh1_$pred_len'_'$ma_type \
    --model $model_name \
    --data ETTh1 \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --heads 1 \
    --patch_len 16 \
    --batch_size 2048 \
    --decomp_kernel 3 7 17 49 \
    --d_model 32 \
    --d_core 32 \
    --d_ff 32 \
    --dropout 0.1 \
    --learning_rate 0.0005 \
    --lradj 'sigmoid'\
    --ma_type $ma_type  | tee logs/$ma_type/$model_name'_ETTh1_'$seq_len'_'$pred_len.log
done
done