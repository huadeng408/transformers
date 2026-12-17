# Copyright 2020 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import tempfile
import unittest
from pathlib import Path

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import (
    require_torch,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import (
        EncoderDecoderModel,
        ModernBertConfig,
        ModernBertDecoderConfig,
        ModernBertDecoderForCausalLM,
        ModernBertDecoderForSequenceClassification,
        ModernBertDecoderModel,
        ModernBertModel,
    )


class ModernBertDecoderModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = ModernBertDecoderModel


@require_torch
class ModernBertDecoderModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = ModernBertDecoderModelTester

    def test_encoder_decoder_cross_attention(self):
        torch.manual_seed(11)
        encoder = ModernBertModel(
            ModernBertConfig(
                vocab_size=32,
                hidden_size=24,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                pad_token_id=0,
                attn_implementation="eager",
            )
        )
        decoder = ModernBertDecoderForCausalLM(
            ModernBertDecoderConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=4,
                local_attention=4,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=None,
                is_decoder=True,
                add_cross_attention=True,
                attn_implementation="eager",
            )
        )
        model = EncoderDecoderModel(encoder=encoder, decoder=decoder).to(torch_device).eval()
        model.config.decoder_start_token_id = 1
        model.generation_config.decoder_start_token_id = 1
        source = torch.tensor([[4, 5, 6, 7, 8, 0]], device=model.device)
        source_mask = source.ne(0).long()
        target = torch.tensor([[1, 9, 10]], device=model.device)
        inputs = {"input_ids": source, "attention_mask": source_mask}

        with torch.no_grad():
            result = model(**inputs, decoder_input_ids=target, use_cache=False, output_attentions=True)
            self.assertEqual(len(result.decoder_attentions), 2)
            self.assertEqual(len(result.cross_attentions), 2)
            for probs in result.cross_attentions:
                self.assertEqual(probs.shape, (1, 4, 3, 6))
                self.assertEqual(torch.count_nonzero(probs[..., -1]).item(), 0)
            changed_source = source.clone()
            changed_source[:, 0] = 11
            changed = model(
                input_ids=changed_source, attention_mask=source_mask, decoder_input_ids=target, use_cache=False
            )
            self.assertFalse(torch.allclose(result.logits, changed.logits))

            prefill = model(**inputs, decoder_input_ids=target[:, :2], use_cache=True)
            step = model(
                encoder_outputs=(prefill.encoder_last_hidden_state,),
                attention_mask=source_mask,
                decoder_input_ids=target[:, 2:],
                cache=prefill.cache,
                use_cache=True,
            )
            torch.testing.assert_close(step.logits[:, 0], result.logits[:, -1], atol=1e-6, rtol=1e-5)

            generation_kwargs = {"max_new_tokens": 3, "return_dict_in_generate": True, "output_logits": True}
            uncached = model.generate(**inputs, use_cache=False, **generation_kwargs)
            cached = model.generate(**inputs, use_cache=True, **generation_kwargs)
            torch.testing.assert_close(cached.sequences, uncached.sequences)
            torch.testing.assert_close(cached.logits, uncached.logits, atol=1e-6, rtol=1e-5)

    def test_from_pretrained_enables_decoder_cross_attention(self):
        config = self.model_tester.get_config()
        encoder_config = ModernBertConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            pad_token_id=config.pad_token_id,
        )
        encoder = ModernBertModel(encoder_config)
        decoder = ModernBertDecoderForCausalLM(config)
        with tempfile.TemporaryDirectory() as tmpdir:
            encoder_path = Path(tmpdir, "encoder")
            decoder_path = Path(tmpdir, "decoder")
            encoder.save_pretrained(encoder_path)
            decoder.save_pretrained(decoder_path)
            model = EncoderDecoderModel.from_encoder_decoder_pretrained(
                encoder_path, decoder_path, encoder_use_kernels=False, decoder_use_kernels=False
            ).eval()

        self.assertTrue(model.decoder.config.add_cross_attention)
        torch.testing.assert_close(model.decoder.get_input_embeddings().weight, decoder.get_input_embeddings().weight)
        with torch.no_grad():
            outputs = model(input_ids=torch.tensor([[4, 5]]), decoder_input_ids=torch.tensor([[1, 2]]))
        self.assertEqual(outputs.logits.shape, (1, 2, config.vocab_size))

    def test_cross_attention_is_opt_in(self):
        config = self.model_tester.get_config()
        model = ModernBertDecoderForCausalLM(config).eval()
        self.assertFalse(config.add_cross_attention)
        self.assertFalse(any("cross_attn" in key for key in model.state_dict()))
        self.assertIsNone(getattr(model(torch.tensor([[1, 2]], device=model.device)), "cross_attentions", None))


@slow
@require_torch
class ModernBertDecoderIntegrationTest(unittest.TestCase):
    def test_inference_causal_lm(self):
        model = ModernBertDecoderForCausalLM.from_pretrained("blab-jhu/test-32m-dec", attn_implementation="eager")
        tokenizer = AutoTokenizer.from_pretrained("blab-jhu/test-32m-dec")

        inputs = tokenizer("Paris is the capital of", return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs)[0]
        expected_shape = torch.Size((1, 7, model.config.vocab_size))
        self.assertEqual(output.shape, expected_shape)

        # compare the actual values for a slice.
        expected_slice = torch.tensor(
            [[[-8.0183, -7.1578, -0.4453], [-6.2909, -6.1557, 4.9063], [-6.7689, -5.8068, 6.1078]]]
        )
        torch.testing.assert_close(output[:, :3, :3], expected_slice, rtol=1e-4, atol=1e-4)

    def test_inference_no_head(self):
        model = ModernBertDecoderModel.from_pretrained("blab-jhu/test-32m-dec", attn_implementation="eager")
        tokenizer = AutoTokenizer.from_pretrained("blab-jhu/test-32m-dec")

        inputs = tokenizer("Paris is the capital of", return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs)[0]
        expected_shape = torch.Size((1, 7, model.config.hidden_size))
        self.assertEqual(output.shape, expected_shape)

        # compare the actual values for a slice.
        expected_slice = torch.tensor(
            [[[-0.0306, -0.0115, 0.0007], [-0.2485, -0.1381, 0.0872], [0.3133, -0.1777, 0.1667]]]
        )
        torch.testing.assert_close(output[:, :3, :3], expected_slice, rtol=1e-4, atol=1e-4)

    def test_generation(self):
        model = ModernBertDecoderForCausalLM.from_pretrained("blab-jhu/test-32m-dec", attn_implementation="eager")
        tokenizer = AutoTokenizer.from_pretrained("blab-jhu/test-32m-dec")

        inputs = tokenizer("The weather today is", return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        output_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # Check that we got some reasonable output
        self.assertEqual(len(output_text), 1)
        self.assertTrue(len(output_text[0]) > len("The weather today is"))

    def test_sliding_window_long_context(self):
        """
        Test that ModernBertDecoder works with sliding window attention for longer sequences.
        """

        model = ModernBertDecoderForCausalLM.from_pretrained("blab-jhu/test-32m-dec", attn_implementation="eager")
        tokenizer = AutoTokenizer.from_pretrained("blab-jhu/test-32m-dec")

        # Create a longer input to test sliding window attention
        long_input = "This is a test. " * 50  # Repeat to make it longer
        inputs = tokenizer(long_input, return_tensors="pt", truncation=True, max_length=512)

        outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False)

        # Check that generation worked with longer context
        self.assertEqual(outputs.shape[0], 1)
        self.assertGreater(outputs.shape[1], inputs["input_ids"].shape[1])

    def test_sequence_classification(self):
        """
        Test that ModernBertDecoderForSequenceClassification works correctly.
        """

        model = ModernBertDecoderForSequenceClassification.from_pretrained(
            "blab-jhu/test-32m-dec", num_labels=2, attn_implementation="eager"
        )
        tokenizer = AutoTokenizer.from_pretrained("blab-jhu/test-32m-dec")

        # Test with sample input
        inputs = tokenizer("This is a positive example.", return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)

        # Check output shape
        expected_shape = (1, 2)  # batch_size=1, num_labels=2
        self.assertEqual(outputs.logits.shape, expected_shape)

        # Test with labels
        labels = torch.tensor([1])
        outputs_with_loss = model(**inputs, labels=labels)

        # Check that loss is computed
        self.assertIsNotNone(outputs_with_loss.loss)
        self.assertTrue(isinstance(outputs_with_loss.loss.item(), float))
