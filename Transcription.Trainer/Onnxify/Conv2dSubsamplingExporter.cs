using Onnxify;
using Onnxify.TorchSharp;
using TorchSharp.Modules;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Onnxify;

/// <summary>
/// Exports Conv2dSubsampling: transpose → unsqueeze → conv1+relu → conv2+relu → transpose+reshape → linear.
/// </summary>
public static class Conv2dSubsamplingExporter
{
    public static IOnnxGraphEdge Export(
        Conv2dSubsampling module,
        OnnxGraph graph,
        IOnnxGraphEdge input,
        int nMels,
        int channels,
        int dModel)
    {
        var name = graph.NextName("conv_sub");
        graph.AddEdge(name);
        var freqOut = ((nMels - 1) / 2 - 1) / 2;

        // (B, nMels, T) → transpose(1,2) → (B, T, nMels)
        var transposed = graph.Transpose(name: $"{name}_tr1",
            options: new TransposeInputOptions
            {
                Data = input,
                Perm = [0, 2, 1],
            });

        // unsqueeze(1) → (B, 1, T, nMels)
        var unsqueezed = graph.Unsqueeze(name: $"{name}_unsq",
            options: new UnsqueezeInputOptions
            {
                Data = transposed,
                Axes = graph.AddTensor<long>(name: $"{name}_unsq_ax", shape: [1], value: [1]),
            });

        // Conv1 + ReLU
        var conv1 = GetChild<Conv2d>(module, "_conv1");
        var c1 = conv1.Export(graph, unsqueezed);
        c1 = graph.Relu(name: $"{name}_relu1", options: new ReluInputOptions { X = c1 });

        // Conv2 + ReLU
        var conv2 = GetChild<Conv2d>(module, "_conv2");
        var c2 = conv2.Export(graph, c1);
        c2 = graph.Relu(name: $"{name}_relu2", options: new ReluInputOptions { X = c2 });

        // c2 shape: (B, C, T', F') → transpose(1,2) → (B, T', C, F') → reshape(B, T', C*F')
        var tr2 = graph.Transpose(name: $"{name}_tr2",
            options: new TransposeInputOptions { Data = c2, Perm = [0, 2, 1, 3] });

        // Reshape: merge last two dims
        var tr2Shape = graph.Shape(name: $"{name}_tr2_shape",
            options: new ShapeInputOptions { Data = tr2 });

        // Gather batch and time dims, concat with [C*F']
        var batchDim = graph.Gather(name: $"{name}_batch_dim",
            options: new GatherInputOptions
            {
                Data = tr2Shape,
                Indices = graph.AddTensor<long>(name: $"{name}_idx0", shape: [1], value: [0]),
                Axis = 0,
            });
        var timeDim = graph.Gather(name: $"{name}_time_dim",
            options: new GatherInputOptions
            {
                Data = tr2Shape,
                Indices = graph.AddTensor<long>(name: $"{name}_idx1", shape: [1], value: [1]),
                Axis = 0,
            });
        var cfDim = graph.AddTensor<long>(name: $"{name}_cf_dim", shape: [1], value: [channels * freqOut]);

        var newShape = graph.Concat(name: $"{name}_new_shape",
            options: new ConcatInputOptions
            {
                In = [batchDim, timeDim, cfDim],
                Axis = 0,
            });

        var reshaped = graph.Reshape(name: $"{name}_reshape",
            options: new ReshapeInputOptions { Data = tr2, Shape = newShape });

        // Linear projection
        var outProj = GetChild<Linear>(module, "_outProj");
        return outProj.Export(graph, reshaped);
    }

    private static T GetChild<T>(TorchSharp.torch.nn.Module module, string fieldName) where T : TorchSharp.torch.nn.Module
    {
        var field = module.GetType().GetField(fieldName,
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException($"Field {fieldName} not found on {module.GetType().Name}");
        return (T)(field.GetValue(module) ?? throw new InvalidOperationException($"Field {fieldName} is null"));
    }
}
