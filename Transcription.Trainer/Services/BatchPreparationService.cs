using Transcription.Trainer.Data;
using Transcription.Trainer.Models;
using TorchSharp;
using static TorchSharp.torch;

namespace Transcription.Trainer.Services;

public class BatchPreparationService
{
    private readonly GrassmannConfig _config;

    public BatchPreparationService(GrassmannConfig config)
    {
        _config = config;
    }

    public (Tensor mel, Tensor melLengths, Tensor targets, Tensor targetLengths)
        Prepare(List<Sample> samples, Device device)
    {
        int maxFrames = samples.Max(s => s.Frames);
        int melBins = _config.NMels;
        int batchSize = samples.Count;

        var flatMel = new float[batchSize * melBins * maxFrames];
        var melLens = new long[batchSize];
        var allTargets = new List<int>();
        var targetLens = new long[batchSize];

        for (int i = 0; i < batchSize; i++)
        {
            var s = samples[i];
            var sampleBins = (int)s.MelBins;
            var sampleFrames = (int)s.Frames;

            var floatCount = s.MelData.Length / 4;
            var floats = new float[floatCount];
            Buffer.BlockCopy(s.MelData, 0, floats, 0, s.MelData.Length);

            var copyBins = Math.Min(sampleBins, melBins);
            var copyFrames = Math.Min(sampleFrames, maxFrames);
            var batchOffset = i * melBins * maxFrames;
            for (int b = 0; b < copyBins; b++)
            {
                var srcRow = b * sampleFrames;
                var dstRow = batchOffset + b * maxFrames;
                var count = Math.Min(copyFrames, floatCount - srcRow);
                if (count > 0)
                    Array.Copy(floats, srcRow, flatMel, dstRow, count);
            }

            melLens[i] = sampleFrames;
            allTargets.AddRange(s.TokenIds);
            targetLens[i] = s.TokenIds.Count;
        }

        // Per-utterance normalization excluding zero-padding
        for (int i = 0; i < batchSize; i++)
        {
            int frames = (int)melLens[i];
            int offset = i * melBins * maxFrames;
            double sum = 0, sumSq = 0;
            int count = melBins * frames;
            for (int b = 0; b < melBins; b++)
                for (int f = 0; f < frames; f++)
                {
                    float v = flatMel[offset + b * maxFrames + f];
                    sum += v;
                    sumSq += v * v;
                }
            float mean = (float)(sum / count);
            float std = (float)Math.Sqrt(sumSq / count - mean * mean) + 1e-6f;
            for (int b = 0; b < melBins; b++)
                for (int f = 0; f < frames; f++)
                {
                    int idx = offset + b * maxFrames + f;
                    flatMel[idx] = (flatMel[idx] - mean) / std;
                }
        }

        var melData = tensor(flatMel, [batchSize, melBins, maxFrames]);
        var melTensor = melData.to(device);
        var melLengths = tensor(melLens, dtype: ScalarType.Int64).to(device);
        var targetTensor = tensor(allTargets.ToArray(), dtype: ScalarType.Int32).to(device);
        var targetLengths = tensor(targetLens, dtype: ScalarType.Int64).to(device);

        return (melTensor, melLengths, targetTensor, targetLengths);
    }
}
