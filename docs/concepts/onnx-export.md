# ONNX export and runtime

An export wraps a PyTorch model in a tensor-input contract, captures its
operations, and lowers them to ONNX. For a cached decoder, the runtime consumes
the new token and its cache, then returns the output and next cache state.

<script setup lang="ts">
import FlowDiagram from './components/FlowDiagram.vue'
</script>

<FlowDiagram label="Cached decoder validation" :steps="[
  'Run PyTorch on a token and past cache', 'Export tensor inputs and cache contract',
  'Run the same input in ONNX Runtime', 'Compare output and next cache'
]" />

Test a zero-length past and then multiple decoding steps. A graph that exports
successfully can still behave differently with input shapes outside the export
example. Test shape variation and eager/runtime parity in the actual execution provider.

Start with a single encoder call. A tensor adapter reconstructs the sequence
record inside the graph, taking features, validity, and positions as separate
inputs. With the project's development dependencies installed, run:

```python
import onnxruntime as ort
import stackformers as sf
import torch
from torch import nn

class EncoderIO(nn.Module):
    def __init__(self):
        super().__init__()
        config = sf.plain_encoder_config(dim=64, heads=1, num_layers=1, ff_mult=3.0)
        self.encoder = sf.TransformerEncoder(config)

    def forward(self, features, valid, positions):
        return self.encoder(sf.PaddedTensor(features, valid, positions))

model = EncoderIO().eval()
features = torch.randn(1, 3, 64)
valid = torch.tensor([[True, True, False]])
positions = torch.arange(3, dtype=torch.float32).reshape(1, 3, 1)
inputs = (features, valid, positions)
names = ["features", "valid", "positions"]

with torch.no_grad():
    expected = model(*inputs)
program = torch.onnx.export(model, inputs, dynamo=True, input_names=names, opset_version=24)
session = ort.InferenceSession(
    program.model_proto.SerializeToString(), providers=["CPUExecutionProvider"]
)
feeds = {name: tensor.numpy() for name, tensor in zip(names, inputs)}
actual, = session.run(None, feeds)
torch.testing.assert_close(torch.from_numpy(actual), expected)
```

The fixed-capacity strategy uses ONNX opset 24 for scatter and valid-prefix
attention. Buffer sharing is a runtime binding decision.
[Inference contracts](../inference.md) and [Compatibility and evidence](../compatibility.md)
list the tested strategies and environments.

## Record the execution contract

When comparing eager and exported results, hold weights, inputs, and dtype fixed.
Report the opset, provider, dynamic axes, and the tolerance used for parity.
The example checks one encoder input shape. A dynamic export study needs a range
of shape cases and boundary values for the exported inputs.
[Export boundaries](../compatibility.md#export-boundaries)
