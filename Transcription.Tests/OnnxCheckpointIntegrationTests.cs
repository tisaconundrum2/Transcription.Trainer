using System.Buffers.Binary;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Npgsql;
using TorchSharp;
using Transcription.Trainer.Models;
using Transcription.Trainer.Onnxify;
using Xunit;
using Xunit.Abstractions;

namespace Transcription.Tests;

/// <summary>
/// Load real checkpoint weights from DB, export ONNX in-process,
/// grab librispeech mel samples, run inference, compare predictions.
/// </summary>
public class OnnxCheckpointIntegrationTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _onnxPath;

    private const string ConnStr =
        "Host=fetchit-mel-db.postgres.database.azure.com;Database=melshards;Username=meladmin;Password=XENyUHj2MdeESbqS3ru1gwJk;SSL Mode=Require;Trust Server Certificate=true;Options=-c default_transaction_read_only=off";

    // Vocab: index 0 = blank (CTC), 1-26 = a-z, 27 = space, 28 = apostrophe
    private const string Vocab = "\0abcdefghijklmnopqrstuvwxyz '";
    private const int BestCheckpointId = 401;

    public OnnxCheckpointIntegrationTests(ITestOutputHelper output)
    {
        _out = output;
        _onnxPath = Path.Combine(Path.GetTempPath(), $"grassmann-integration-{BestCheckpointId}.onnx");
    }

    public void Dispose() { }

    [Fact]
    public async Task RealCheckpoint_OnnxProducesTranscriptions()
    {
        var onnxPath = await ExportCheckpointToOnnx(BestCheckpointId);
        var samples = await LoadLibrispeechSamples(5);
        Assert.NotEmpty(samples);

        using var session = new InferenceSession(onnxPath);
        _out.WriteLine($"Inputs: {string.Join(", ", session.InputMetadata.Select(x => $"{x.Key} [{string.Join(",", x.Value.Dimensions)}]"))}");
        _out.WriteLine($"Outputs: {string.Join(", ", session.OutputMetadata.Select(x => $"{x.Key} [{string.Join(",", x.Value.Dimensions)}]"))}");
        _out.WriteLine("");

        foreach (var (sampleId, mel, melBins, frames, transcript) in samples)
        {
            var inputTensor = new DenseTensor<float>(mel, [1, melBins, frames]);
            using var results = session.Run([NamedOnnxValue.CreateFromTensor("mel", inputTensor)]);
            var output = results.First().AsTensor<float>();

            var prediction = CtcDecode(output.ToArray(), output.Dimensions[0], output.Dimensions[2]);

            _out.WriteLine($"Sample: {sampleId} ({frames} frames)");
            _out.WriteLine($"  Ground truth: \"{transcript}\"");
            _out.WriteLine($"  Prediction:   \"{prediction}\"");
            _out.WriteLine($"  Shape: [{string.Join(", ", output.Dimensions.ToArray())}]");
            _out.WriteLine("");

            Assert.Equal(3, output.Dimensions.Length);
            Assert.Equal(1, output.Dimensions[1]);
            Assert.Equal(29, output.Dimensions[2]);
        }
    }

    [Fact]
    public async Task RealCheckpoint_OnnxMatchesTorchSharp()
    {
        var config = new GrassmannConfig();
        var model = new GrassmannTranscriptionModel(config);
        model.eval();
        await LoadCheckpointWeights(model, BestCheckpointId);

        GrassmannModelExporter.ExportToFile(model, config, _onnxPath);
        _out.WriteLine($"ONNX exported: {new FileInfo(_onnxPath).Length / 1024 / 1024} MB");

        using var session = new InferenceSession(_onnxPath);
        var samples = await LoadLibrispeechSamples(3);

        foreach (var (sampleId, mel, melBins, frames, transcript) in samples)
        {
            // TorchSharp
            using var input = torch.tensor(mel, [1, melBins, frames]);
            torch.Tensor torchOut;
            using (torch.no_grad())
                torchOut = model.forward(input);
            var torchText = CtcDecode(torchOut.data<float>().ToArray(),
                (int)torchOut.shape[0], (int)torchOut.shape[2]);

            // ONNX
            var onnxInput = new DenseTensor<float>(mel, [1, melBins, frames]);
            using var results = session.Run([NamedOnnxValue.CreateFromTensor("mel", onnxInput)]);
            var onnxOut = results.First().AsTensor<float>();
            var onnxText = CtcDecode(onnxOut.ToArray(), onnxOut.Dimensions[0], onnxOut.Dimensions[2]);

            var torchData = torchOut.data<float>().ToArray();
            var onnxData = onnxOut.ToArray();
            double maxDiff = 0;
            for (int i = 0; i < torchData.Length; i++)
                maxDiff = Math.Max(maxDiff, Math.Abs(torchData[i] - onnxData[i]));

            _out.WriteLine($"Sample: {sampleId}");
            _out.WriteLine($"  Ground truth: \"{transcript}\"");
            _out.WriteLine($"  TorchSharp:   \"{torchText}\"");
            _out.WriteLine($"  ONNX:         \"{onnxText}\"");
            _out.WriteLine($"  Max diff:     {maxDiff:E3}");
            _out.WriteLine("");

            Assert.Equal(torchText, onnxText);
        }
    }

    private async Task<string> ExportCheckpointToOnnx(int checkpointId)
    {
        if (File.Exists(_onnxPath) && new FileInfo(_onnxPath).Length > 1_000_000)
        {
            _out.WriteLine($"Using cached: {_onnxPath} ({new FileInfo(_onnxPath).Length / 1024 / 1024} MB)");
            return _onnxPath;
        }

        _out.WriteLine($"Loading checkpoint {checkpointId} from DB...");
        var config = new GrassmannConfig();
        var model = new GrassmannTranscriptionModel(config);
        model.eval();
        await LoadCheckpointWeights(model, checkpointId);

        _out.WriteLine("Exporting to ONNX...");
        GrassmannModelExporter.ExportToFile(model, config, _onnxPath);
        _out.WriteLine($"Exported: {new FileInfo(_onnxPath).Length / 1024 / 1024} MB");
        return _onnxPath;
    }

    private static async Task LoadCheckpointWeights(GrassmannTranscriptionModel model, int checkpointId)
    {
        await using var conn = new NpgsqlConnection(ConnStr);
        await conn.OpenAsync();
        await using var cmd = new NpgsqlCommand(
            "SELECT model_data FROM checkpoints WHERE id = @id", conn);
        cmd.Parameters.AddWithValue("id", checkpointId);
        cmd.CommandTimeout = 300;
        var bytes = (byte[]?)await cmd.ExecuteScalarAsync()
            ?? throw new Exception($"Checkpoint {checkpointId} not found");
        using var ms = new MemoryStream(bytes);
        model.load(ms);
    }

    private static async Task<List<(string id, float[] mel, int melBins, int frames, string transcript)>> LoadLibrispeechSamples(int count)
    {
        var results = new List<(string, float[], int, int, string)>();
        await using var conn = new NpgsqlConnection(ConnStr);
        await conn.OpenAsync();

        await using var cmd = new NpgsqlCommand(
            "SELECT id, mel_bins, frames, mel_data, transcript FROM samples " +
            "WHERE trainable AND transcript IS NOT NULL AND LENGTH(transcript) > 10 " +
            "AND frames BETWEEN 80 AND 300 AND dataset = 'librispeech' " +
            $"ORDER BY RANDOM() LIMIT {count}", conn);
        cmd.CommandTimeout = 60;

        await using var reader = await cmd.ExecuteReaderAsync();
        while (await reader.ReadAsync())
        {
            var id = reader.GetString(0);
            var melBins = reader.GetInt16(1);
            var frames = reader.GetInt16(2);
            var melBytes = (byte[])reader[3];
            var transcript = reader.GetString(4);

            var mel = new float[melBytes.Length / 4];
            for (int i = 0; i < mel.Length; i++)
                mel[i] = BinaryPrimitives.ReadSingleLittleEndian(melBytes.AsSpan(i * 4));

            results.Add((id, mel, melBins, frames, transcript));
        }
        return results;
    }

    private static string CtcDecode(float[] logits, int numFrames, int vocabSize)
    {
        var chars = new List<char>();
        int prev = -1;
        for (int t = 0; t < numFrames; t++)
        {
            int maxIdx = 0;
            float maxVal = float.NegativeInfinity;
            for (int v = 0; v < vocabSize; v++)
            {
                float val = logits[t * vocabSize + v];
                if (val > maxVal) { maxVal = val; maxIdx = v; }
            }
            if (maxIdx != 0 && maxIdx != prev)
                chars.Add(maxIdx < Vocab.Length ? Vocab[maxIdx] : '?');
            prev = maxIdx;
        }
        return new string(chars.ToArray());
    }
}
