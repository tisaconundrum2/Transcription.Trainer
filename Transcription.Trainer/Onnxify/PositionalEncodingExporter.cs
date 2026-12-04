using Onnxify;
using Onnxify.TorchSharp;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Onnxify;

/// <summary>
/// Exports PositionalEncoding as a precomputed constant add + dropout.
/// The sinusoidal table is baked into the ONNX graph as an initializer.
/// </summary>
public static class PositionalEncodingExporter
{
    public static IOnnxGraphEdge Export(
        PositionalEncoding module,
        OnnxGraph graph,
        IOnnxGraphEdge input,
        int maxSeqLen,
        int dModel)
    {
        var name = graph.NextName("pos_enc");
        graph.AddEdge(name);

        // Bake the full sinusoidal table as a constant initializer (1, maxSeqLen, dModel)
        var peData = new float[maxSeqLen * dModel];
        for (int pos = 0; pos < maxSeqLen; pos++)
        {
            for (int i = 0; i < dModel / 2; i++)
            {
                var angle = (float)(pos / Math.Pow(10000.0, 2.0 * i / dModel));
                peData[pos * dModel + 2 * i] = MathF.Sin(angle);
                peData[pos * dModel + 2 * i + 1] = MathF.Cos(angle);
            }
        }

        var peConst = graph.AddTensor(
            name: $"{name}_table",
            shape: [1, maxSeqLen, dModel],
            value: peData);

        // Slice to actual sequence length: pe[:, :seqLen, :]
        // At inference time seqLen is dynamic, so we use the shape of the input
        var inputShape = graph.Shape(
            name: $"{name}_input_shape",
            options: new ShapeInputOptions { Data = input });

        var seqLenDim = graph.Gather(
            name: $"{name}_seq_len",
            options: new GatherInputOptions
            {
                Data = inputShape,
                Indices = graph.AddTensor<long>(name: $"{name}_axis1", shape: [1], value: [1]),
                Axis = 0,
            });

        var starts = graph.AddTensor<long>(name: $"{name}_starts", shape: [1], value: [0]);
        var axes = graph.AddTensor<long>(name: $"{name}_axes", shape: [1], value: [1]);

        var peSliced = graph.Slice(
            name: $"{name}_slice",
            options: new SliceInputOptions
            {
                Data = peConst,
                Starts = starts,
                Ends = seqLenDim,
                Axes = axes,
            });

        // x = x + pe
        var added = graph.Add(
            name: $"{name}_add",
            options: new AddInputOptions { A = input, B = peSliced });

        // Dropout is identity at inference
        return graph.Dropout(
            name: $"{name}_dropout",
            options: new DropoutInputOptions { Data = added }).Output;
    }
}
