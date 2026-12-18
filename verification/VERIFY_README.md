# Protocol B Independent Verification

Verify the Protocol B test and train parquet exports against `results.json` using:

```bash
python verify_protocol_b.py --dir .
```

## Reference SHA-256 Hashes

- `features_dataset_full.parquet`: `5571043cd10fc46fc6038835c75137cc40596d14a18df270ccc9ae9afcc9e891`
- `labeled_dataset_full.parquet`: `75c89072f0142908739d483f9f9e01431f5dcd9a46bb886269b1584de5af81d2`
- `protocol_b_test_rows.parquet`: `ea351bca11e99830a59f533a933c3ae7b57c183a75352cd7d6d59c7617158297`
- `protocol_b_train_rows.parquet`: `b12fa5dd24964e69b3394b8c6590735d15055adac3cf30fec477ead2fc7580bd`
