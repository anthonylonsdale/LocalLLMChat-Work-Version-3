using System.Text;

namespace LocalLLMChat.Rag;

public class PromptBuilder
{
    private readonly RagConfig _config;

    public PromptBuilder(RagConfig config)
    {
        _config = config;
    }

    public PromptBuildResult Build(string question, IReadOnlyList<(DocumentChunk chunk, float score)> contexts)
    {
        var sb = new StringBuilder();
        var usedContexts = new List<(DocumentChunk chunk, float score)>();

        // Build context section
        var contextSection = new StringBuilder();
        var total = 0;
        var maxChars = Math.Min(_config.MaxContextChars, 3000); // keep rag context compact to avoid ctx overflow
        foreach (var (chunk, score) in contexts)
        {
            var next = chunk.Text ?? string.Empty;
            var candidateLength = total + next.Length;
            if (candidateLength > maxChars) break;
            total = candidateLength;

            var link = BuildSourceLink(chunk);
            contextSection.AppendLine($"[Source: {link} #{chunk.ChunkIndex}]");
            contextSection.AppendLine(next);
            contextSection.AppendLine();
            usedContexts.Add((chunk, score));
        }

        // Use Llama-2-Chat format
        sb.AppendLine("[INST] <<SYS>>");
        sb.AppendLine("You are a helpful assistant. Answer questions using ONLY the provided context. If the context doesn't contain enough information, say you don't know. Be concise and factual. If you used context, cite the source.");
        sb.AppendLine("<</SYS>>");
        sb.AppendLine();

        if (total > 0)
        {
            sb.AppendLine("Context:");
            sb.Append(contextSection);
        }
        else
        {
            sb.AppendLine("No relevant context found in the documents.");
            sb.AppendLine();
        }

        sb.AppendLine($"Question: {question} [/INST]");

        return new PromptBuildResult
        {
            Prompt = sb.ToString(),
            UsedContexts = usedContexts
        };
    }

    private static string BuildSourceLink(DocumentChunk chunk)
    {
        // Prefer SourceId as the display name, but fall back to file name.
        var display = string.IsNullOrWhiteSpace(chunk.SourceId)
            ? Path.GetFileName(chunk.SourcePath)
            : chunk.SourceId;
        var encodedId = Uri.EscapeDataString(chunk.SourceId);
        var downloadUrl = string.IsNullOrWhiteSpace(chunk.SourceId)
            ? string.Empty
            : $"/Rag/Download/{encodedId}";

        // If we don't have an ID, just return the display name.
        if (string.IsNullOrWhiteSpace(downloadUrl))
        {
            return display;
        }

        // Use markdown-style hyperlink so downstream rendering can make it clickable.
        return $"[{display}]({downloadUrl})";
    }
}

public class PromptBuildResult
{
    public string Prompt { get; set; } = string.Empty;
    public List<(DocumentChunk chunk, float score)> UsedContexts { get; set; } = new();
}
