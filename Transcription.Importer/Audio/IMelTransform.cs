namespace Transcription.Importer.Audio;

public interface IMelTransform
{
    int MelBins { get; }
    int SampleRate { get; }

    /// <summary>
    /// Computes a normalized log-mel spectrogram from raw PCM audio.
    /// Returns mel values in [melBins × frames] layout and the frame count.
    /// </summary>
    (float[] Values, int Frames) Compute(ReadOnlySpan<float> audio);

    /// <summary>
    /// Serializes mel float[] to byte[] (little-endian float32) for DB storage.
    /// </summary>
    byte[] ToBytes(ReadOnlySpan<float> values);
}
