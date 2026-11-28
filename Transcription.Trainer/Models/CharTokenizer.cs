namespace Transcription.Trainer.Models;

/// <summary>
/// Character-level tokenizer: a-z=1..26, space=27, apostrophe=28, blank=0.
/// Matches the Python training pipeline's 29-token vocab.
/// </summary>
public static class CharTokenizer
{
    public const int Blank = 0;
    public const int VocabSize = 29;

    private static readonly Dictionary<char, int> CharToId = new();
    private static readonly Dictionary<int, char> IdToChar = new();

    static CharTokenizer()
    {
        for (int i = 0; i < 26; i++)
        {
            CharToId[(char)('a' + i)] = i + 1;
            IdToChar[i + 1] = (char)('a' + i);
        }
        CharToId[' '] = 27;
        IdToChar[27] = ' ';
        CharToId['\''] = 28;
        IdToChar[28] = '\'';
    }

    public static int[] Encode(string text)
    {
        var tokens = new List<int>(text.Length);
        foreach (var ch in text.ToLowerInvariant())
            if (CharToId.TryGetValue(ch, out var id))
                tokens.Add(id);
        return tokens.ToArray();
    }

    public static string Decode(int[] tokenIds)
    {
        var chars = new char[tokenIds.Length];
        int len = 0;
        int prev = -1;
        foreach (var id in tokenIds)
        {
            if (id == Blank) { prev = id; continue; }
            if (id == prev) continue;
            if (IdToChar.TryGetValue(id, out var ch))
                chars[len++] = ch;
            prev = id;
        }
        return new string(chars, 0, len);
    }
}
