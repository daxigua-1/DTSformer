ma_type=ema

if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/"$ma_type ]; then
    mkdir ./logs/$ma_type
fi

model_name=DTSformer
seq_len=96

for model_name in DTSformer
do
for pred_len in 96
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/exchange_rate/ \
    --data_path exchange_rate.csv \
    --model_id exchange_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 8 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 32 \
    --d_model 64 \
    --d_core 64 \
    --d_ff 128 \
    --learning_rate 0.00001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type| tee logs/$ma_type/$model_name'_exchange_'$seq_len'_'$pred_len.log
done

for pred_len in 192
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/exchange_rate/ \
    --data_path exchange_rate.csv \
    --model_id exchange_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 8 \
    --des 'Exp' \
    --itr 1 \
    --heads 4 \
    --batch_size 32 \
    --decomp_kernel 3 7 17 49 \
    --d_model 128 \
    --d_core 64 \
    --d_ff 128 \
    --learning_rate 0.00001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_exchange_'$seq_len'_'$pred_len.log
done
for pred_len in 336
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/exchange_rate/ \
    --data_path exchange_rate.csv \
    --model_id exchange_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 8 \
    --des 'Exp' \
    --itr 1 \
    --batch_size 32 \
    --decomp_kernel 3 7 17 49 \
    --d_model 128 \
    --d_core 64 \
    --d_ff 128 \
    --learning_rate 0.00001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_exchange_'$seq_len'_'$pred_len.log
done
for pred_len in 720
do
  python -u run.py \
    --is_training 1 \
    --root_path ./dataset/exchange_rate/ \
    --data_path exchange_rate.csv \
    --model_id exchange_$pred_len'_'$ma_type \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --pred_len $pred_len \
    --enc_in 8 \
    --des 'Exp' \
    --itr 1 \
    --patch_len 12 \
    --batch_size 32 \
    --decomp_kernel 3 7 17 49 \
    --d_model 256 \
    --d_core 256 \
    --d_ff 512 \
    --learning_rate 0.0001 \
    --lradj 'sigmoid'\
    --ma_type $ma_type | tee logs/$ma_type/$model_name'_exchange_'$seq_len'_'$pred_len.log
done

done