# 04. Proprietary Micro-Model Zoo & `.fbm` Binary Spec

## Zero Pretrained Weights
- Strictly zero Hugging Face / external pretrained checkpoints or LLM calls on `/v1/rank` or evolution.
- Unicode sanitizer before all text models: strip `Cf`/`Cc`/`Mn`/invisible/bidi codepoints, NFKC normalize, confusable homoglyph fold, lowercase, cap 4,096 bytes.

## Models
1. **`Frost-Text`** (524K params, ~524 KB INT8): keyed SipHash-2-4 char 3/4/5-grams (`B=16,384`, weights `10/5/1`, `log(1+cnt)`), 32-d table + MLP (`32->64->64`) -> `S^63`. Trained w/ VICReg (`25,25,1`). Day-0 B0 uses fixed orthogonal projection (`32->64`).
2. **`Frost-Embed`** (~256 KB for 1M IDs): Quotient-Remainder (`m=1024`) `W_q[id//m] * W_r[id%m]`.
3. **`Frost-Retrieve`** (Asymmetric Two-Tower):
   - Query (`144->96->64`, 19.7 KB INT8, L1d resident): `u_slow(64) || u_fast(64) || ctx(16)`.
   - Item (`128->96->64`, async write-time): `text_vec(64) || qr_author(32) || meta_age(32)`.
   - Mixed Negative Sampling (255 in-batch + 128 OOB), `log Q'` correction, Example Age (`0` at serve). Shared `space_version_id`.
4. **`Frost-Index`** (HNSW-SQ8 + 64-bit Binary Filter):
   - 64-byte aligned INT8 (`M=16, ef_construction=128, ef_search=64`), EdgeVDB diversity-preserving neighbor trimming on insert/overflow, RoaringBitmap tombstones + compaction (`>15%`).
5. **`Frost-Rank`** (4,225 params, 4.1 KB INT8, L1d resident): `32->64->32->1` trained with `0.7*IPS-LambdaLoss + 0.3*NeuralNDCG@20`.
6. **`Frost-Vision`** (94,449 params, ~110–130 KB INT8): `64x64x3` + `32-d` stats -> 4 DW+PW stages -> `S^63` + `head_style(10)` + `head_arousal(6)` + `head_bait(1)`.
7. **`Frost-Byte`** (Optional Phase-4 Cluster-2): 4-block 1.58-bit Ternary Mamba-2 (`d_model=128`, `<= 2.0 MB`), gated on `>=10K` posts & `>=50K` S2 events + `>=+0.04` F1 gain across 3 seeds.

## `.fbm` Binary Bundle (128B Header + 64B-Aligned Tensors)
- Magic `b"FBMV0001"`, `format_version=1`, `model_kind`, `space_version_id`, `created_unix_ms`, `tensor_count`, `flags`, `payload_len_bytes (<= 5_242_880)`, `header_crc32c`, `payload_crc32c`, `ed25519_sig[64]`, `reserved_zero`.
- Must pass CRC32C, Ed25519, `space_version_id`, and `< 1e-3` native-vs-Python parity across 1,000 golden inputs before atomic pointer swap.
