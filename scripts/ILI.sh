ma_type=ema

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/"$ma_type ]; then
    mkdir ./logs/$ma_type
fi

model_name=DTSformer
seq_len=36

for model_name in DTSformer
do
for pred_len in 24
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/illness/ \
    --data_path national_illness.csv \
    --model_id ili_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 18 \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 32 \
    --d_model 64 \
    --d_core 64 \
    --d_ff 128 \
    --learning_rate 0.01 \
    --lradj 'type3'\
    --patch_len 6 \
    --stride 3 \
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ili_'$seq_len'_'$pred_len.log
done
for pred_len in 36
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/illness/ \
    --data_path national_illness.csv \
    --model_id ili_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 18 \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --heads 3 \
    --batch_size 32 \
    --decomp_kernel 3 7 17 49 \
    --d_model 64 \
    --d_core 64 \
    --d_ff 128 \
    --learning_rate 0.01 \
    --lradj 'type3'\
    --patch_len 6 \
    --stride 3 \
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ili_'$seq_len'_'$pred_len.log
done
for pred_len in 48
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/illness/ \
    --data_path national_illness.csv \
    --model_id ili_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 18 \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 32 \
    --decomp_kernel 3 7 17 49 \
    --d_model 64 \
    --d_core 64 \
    --d_ff 128 \
    --learning_rate 0.01 \
    --lradj 'type3'\
    --patch_len 6 \
    --stride 3 \
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ili_'$seq_len'_'$pred_len.log
done
for pred_len in 60
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/illness/ \
    --data_path national_illness.csv \
    --model_id ili_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 18 \
    --pred_len $pred_len \
    --enc_in 7 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 32 \
    --d_model 64 \
    --d_core 64 \
    --d_ff 128 \
    --learning_rate 0.01 \
    --lradj 'type3'\
    --patch_len 6 \
    --stride 3 \
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_ili_'$seq_len'_'$pred_len.log
done
done