using Onnxify;
using Onnxify.TorchSharp;
using TorchSharp.Modules;
using Transcription.Trainer.Models;

namespace Transcription.Trainer.Onnxify;

/// <summary>
/// Exports AblationConformerBlock: +½FFN1 → +AblationMixer(gated) → +ConvModule → +½FFN2 → LayerNorm.
/// </summary>
public static class AblationConformerBlockExporter
{
    public static IOnnxGraphEdge Export(
        AblationConformerBlock block,
        OnnxGraph graph,
        IOnnxGraphEdge x,
        GrassmannConfig config)
    {
        // Reserve the base name so NextName increments for each block
        var name = graph.NextName("conformer");
        graph.AddEdge(name);
        var halfConst = graph.AddTensor(name: $"{name}_half", shape: [1], value: [0.5f]);
        var oneConst = graph.AddTensor(name: $"{name}_one", shape: [1], value: [1f]);

        // Half-step FFN 1: x = x + 0.5 * ffn1(normFfn1(x))
        var normFfn1 = GetChild<LayerNorm>(block, "_normFfn1");
        var ffn1 = GetChild<Sequential>(block, "_ffn1");
        var n1 = normFfn1.Export(graph, x);
        var f1 = ffn1.Export(graph, n1);
        var f1Scaled = graph.Mul(name: $"{name}_ffn1_scale",
            options: new MulInputOptions { A = f1, B = halfConst });
        x = graph.Add(name: $"{name}_ffn1_res",
            options: new AddInputOptions { A = x, B = f1Scaled });

        // Mixer: g = mixer(x), alpha = sigmoid(wGate(cat[x,g])), mixed = x + (1-alpha)*(g-x)
        var mixer = GetChild<AblationMixer>(block, "_mixer");
        var g = AblationMixerExporter.Export(mixer, graph, x,
            config.WindowOffsets, config.TwoSided, config.RReduced, config.Eps);

        var catXG = graph.Concat(name: $"{name}_cat_xg",
            options: new ConcatInputOptions { In = [x, g], Axis = -1 });

        var wGate = GetChild<Linear>(block, "_wGate");
        var gateOut = wGate.Export(graph, catXG);
        var alpha = graph.Sigmoid(name: $"{name}_alpha",
            options: new SigmoidInputOptions { X = gateOut });

        // (1 - alpha)
        var oneMinusAlpha = graph.Sub(name: $"{name}_one_minus_alpha",
            options: new SubInputOptions { A = oneConst, B = alpha });

        // (g - x)
        var gMinusX = graph.Sub(name: $"{name}_g_minus_x",
            options: new SubInputOptions { A = g, B = x });

        // mixed = x + (1-alpha) * (g-x)
        var mixedDelta = graph.Mul(name: $"{name}_mixed_delta",
            options: new MulInputOptions { A = oneMinusAlpha, B = gMinusX });
        var mixed = graph.Add(name: $"{name}_mixed",
            options: new AddInputOptions { A = x, B = mixedDelta });

        // x = x + dropout(normMix(mixed))
        var normMix = GetChild<LayerNorm>(block, "_normMix");
        var mixNormed = normMix.Export(graph, mixed);
        var mixDropped = graph.Dropout(name: $"{name}_drop_mix",
            options: new DropoutInputOptions { Data = mixNormed }).Output;
        x = graph.Add(name: $"{name}_mix_res",
            options: new AddInputOptions { A = x, B = mixDropped });

        // ConvModule: x = x + conv(x)
        var conv = GetChild<ConvModule>(block, "_conv");
        var convOut = ConvModuleExporter.Export(conv, graph, x);
        x = graph.Add(name: $"{name}_conv_res",
            options: new AddInputOptions { A = x, B = convOut });

        // Half-step FFN 2: x = x + 0.5 * ffn2(normFfn2(x))
        var normFfn2 = GetChild<LayerNorm>(block, "_normFfn2");
        var ffn2 = GetChild<Sequential>(block, "_ffn2");
        var n2 = normFfn2.Export(graph, x);
        var f2 = ffn2.Export(graph, n2);
        var f2Scaled = graph.Mul(name: $"{name}_ffn2_scale",
            options: new MulInputOptions { A = f2, B = halfConst });
        x = graph.Add(name: $"{name}_ffn2_res",
            options: new AddInputOptions { A = x, B = f2Scaled });

        // Final LayerNorm
        var normOut = GetChild<LayerNorm>(block, "_normOut");
        return normOut.Export(graph, x);
    }

    private static T GetChild<T>(TorchSharp.torch.nn.Module module, string fieldName) where T : TorchSharp.torch.nn.Module
    {
        var field = module.GetType().GetField(fieldName,
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException($"Field {fieldName} not found on {module.GetType().Name}");
        return (T)(field.GetValue(module) ?? throw new InvalidOperationException($"Field {fieldName} is null"));
    }
}
