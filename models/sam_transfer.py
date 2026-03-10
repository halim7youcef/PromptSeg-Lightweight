import torch

def transfer_sam_weights(decoder, sam_mask_decoder):
    n_attn = 0; n_norm = 0; n_tok = 0
    sam_layers = sam_mask_decoder.transformer.layers  # SAM-base has 2 layers

    for i, (our_blk, sam_blk) in enumerate(zip(decoder.layers, sam_layers)):
        for our_mha, sam_attn_name in [
            (our_blk.sa,  "self_attn"),
            (our_blk.t2i, "cross_attn_token_to_image"),
            (our_blk.i2t, "cross_attn_image_to_token"),
        ]:
            sam_attn = getattr(sam_blk, sam_attn_name, None)
            if sam_attn is None:
                continue
            try:
                # Reconstruct MHA in_proj_weight from SAM's separate projections
                q = sam_attn.q_proj.weight.data
                k = sam_attn.k_proj.weight.data
                v = sam_attn.v_proj.weight.data
                our_mha.in_proj_weight.data.copy_(torch.cat([q, k, v], dim=0))
                if sam_attn.q_proj.bias is not None:
                    our_mha.in_proj_bias.data.copy_(torch.cat([
                        sam_attn.q_proj.bias.data,
                        sam_attn.k_proj.bias.data,
                        sam_attn.v_proj.bias.data,
                    ]))
                our_mha.out_proj.weight.data.copy_(sam_attn.out_proj.weight.data)
                if sam_attn.out_proj.bias is not None:
                    our_mha.out_proj.bias.data.copy_(sam_attn.out_proj.bias.data)
                n_attn += 1
            except Exception as e:
                print(f"   [warn] attn layer {i} {sam_attn_name}: {e}")

        # Transfer layer norms (all LayerNorm(256) — same shape)
        for our_norm, sam_norm_name in [
            (our_blk.n1, "layer_norm1"),
            (our_blk.n3, "layer_norm2"),
            (our_blk.n4, "layer_norm3"),
            (our_blk.n5, "layer_norm4"),
        ]:
            sam_norm = getattr(sam_blk, sam_norm_name, None)
            if sam_norm is not None:
                try:
                    our_norm.weight.data.copy_(sam_norm.weight.data)
                    our_norm.bias.data.copy_(sam_norm.bias.data)
                    n_norm += 1
                except Exception:
                    pass

    # Transfer token embeddings
    try:
        decoder.iou_tok.weight.data.copy_(sam_mask_decoder.iou_token.weight.data)
        # SAM has 4 mask tokens — take the first one
        decoder.mask_tok.weight.data.copy_(sam_mask_decoder.mask_tokens.weight.data[0:1])
        n_tok = 2
    except Exception as e:
        print(f"   [warn] token transfer: {e}")

    print(f"   SAM transfer — attention blocks: {n_attn}  layer norms: {n_norm}  tokens: {n_tok}")
    return n_attn + n_norm + n_tok
