"""İnternetsiz duman testi için minik, rastgele başlatılmış TrOCR benzeri model.
Gerçek deneylerde KULLANILMAZ; yalnızca hattın uçtan uca çalıştığını doğrular."""
from transformers import (PreTrainedTokenizerFast, TrOCRConfig, TrOCRForCausalLM,
                          ViTConfig, ViTImageProcessor, ViTModel, VisionEncoderDecoderModel)


def build_tiny():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    import random
    from .synth import random_plate_text
    from .vocab import format_plate
    rng = random.Random(0)
    corpus = [format_plate(random_plate_text(rng)) for _ in range(3000)]
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=["<s>", "<pad>", "</s>", "<unk>"],
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import processors, decoders
    t.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
                                  unk_token="<unk>", cls_token="<s>", sep_token="</s>")
    enc = ViTConfig(image_size=384, patch_size=32, hidden_size=64, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=128)
    dec = TrOCRConfig(vocab_size=len(tok), d_model=64, decoder_layers=2, decoder_attention_heads=2,
                      decoder_ffn_dim=128, max_position_embeddings=64, pad_token_id=1, bos_token_id=0,
                      eos_token_id=2, decoder_start_token_id=2, cross_attention_hidden_size=64)
    model = VisionEncoderDecoderModel(encoder=ViTModel(enc, add_pooling_layer=False), decoder=TrOCRForCausalLM(dec))
    model.config.decoder_start_token_id = 2
    model.config.pad_token_id = 1
    model.config.eos_token_id = 2
    ip = ViTImageProcessor(size={"height": 384, "width": 384}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    return model, ip, tok
