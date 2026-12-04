using Onnxify;
using Onnxify.TorchSharp;
using TorchSharp.Modules;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Onnxify;

/// <summary>
/// Exports ConvModule: LN → PW1(GLU) → DW Conv → BN → SiLU → PW2 → Dropout.
/// </summary>
public static class ConvModuleExporter
{
    public static IOnnxGraphEdge Export(
        ConvModule module,
        OnnxGraph graph,
        IOnnxGraphEdge input)
    {
        var name = graph.NextName("conv_mod");
        graph.AddEdge(name);

        // LayerNorm
        var ln = GetChild<LayerNorm>(module, "_ln");
        var x = ln.Export(graph, input);

        // Transpose (B, T, D) → (B, D, T) for Conv1d
        x = graph.Transpose(name: $"{name}_tr1",
            options: new TransposeInputOptions { Data = x, Perm = [0, 2, 1] });

        // Pointwise expansion Conv1d
        var pw1 = GetChild<Conv1d>(module, "_pw1");
        x = pw1.Export(graph, x);

        // GLU on dim=1: split in half, sigmoid gate
        var splits = graph.Split(name: $"{name}_split",
            options: new SplitInputOutputOptions
            {
                Input = x,
                Axis = 1,
                NumOutputs = 2,
                Out = [graph.AddEdge($"{name}_split_0"), graph.AddEdge($"{name}_split_1")],
            });
        var gate = graph.Sigmoid(name: $"{name}_gate",
            options: new SigmoidInputOptions { X = splits[1] });
        x = graph.Mul(name: $"{name}_glu",
            options: new MulInputOptions { A = splits[0], B = gate });

        // Depthwise Conv1d
        var dw = GetChild<Conv1d>(module, "_dw");
        x = dw.Export(graph, x);

        // BatchNorm1d
        var bn = GetChild<BatchNorm1d>(module, "_bn");
        x = bn.Export(graph, x);

        // SiLU
        x = graph.Mul(name: $"{name}_silu",
            options: new MulInputOptions
            {
                A = x,
                B = graph.Sigmoid(name: $"{name}_silu_sig",
                    options: new SigmoidInputOptions { X = x }),
            });

        // Pointwise projection Conv1d
        var pw2 = GetChild<Conv1d>(module, "_pw2");
        x = pw2.Export(graph, x);

        // Dropout (identity at inference)
        x = graph.Dropout(name: $"{name}_drop",
            options: new DropoutInputOptions { Data = x }).Output;

        // Transpose back (B, D, T) → (B, T, D)
        return graph.Transpose(name: $"{name}_tr2",
            options: new TransposeInputOptions { Data = x, Perm = [0, 2, 1] });
    }

    private static T GetChild<T>(TorchSharp.torch.nn.Module module, string fieldName) where T : TorchSharp.torch.nn.Module
    {
        var field = module.GetType().GetField(fieldName,
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException($"Field {fieldName} not found on {module.GetType().Name}");
        return (T)(field.GetValue(module) ?? throw new InvalidOperationException($"Field {fieldName} is null"));
    }
}
