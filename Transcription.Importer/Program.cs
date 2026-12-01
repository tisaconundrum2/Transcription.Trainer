using Azure.Storage.Blobs;
using Microsoft.EntityFrameworkCore;
using Transcription.Importer;
using Transcription.Importer.Audio;
using Transcription.Importer.Datasets;
using Transcription.Trainer.Data;

var builder = Host.CreateApplicationBuilder(args);

builder.Services.AddDbContext<MelShardsContext>(options =>
    options.UseNpgsql(builder.Configuration.GetConnectionString("DefaultConnection")));

builder.Services.AddHttpClient();

// Register dataset downloaders — comment out any you don't need
var importConfig = builder.Configuration.GetSection("Import");

string? azBlobConn = importConfig["AzBlobConnection"]
    ?? Environment.GetEnvironmentVariable("AZ_BLOB_CONNECTION");
if (!string.IsNullOrEmpty(azBlobConn))
{
    string azBlobContainer = importConfig["AzBlobContainer"] ?? "mel-shards";
    builder.Services.AddSingleton(new BlobContainerClient(azBlobConn, azBlobContainer));
    builder.Services.AddSingleton<IDatasetDownloader, FetchitBlobDownloader>();
}

builder.Services.AddSingleton<IMelTransform>(new MelTransform());

string? hfToken = builder.Configuration["HF_TOKEN_RD"]
    ?? Environment.GetEnvironmentVariable("HF_TOKEN_RD");

builder.Services.AddSingleton<IDatasetDownloader>(sp =>
    new LibriSpeechDownloader(
        sp.GetRequiredService<IHttpClientFactory>().CreateClient(),
        sp.GetRequiredService<IMelTransform>(),
        sp.GetRequiredService<ILogger<LibriSpeechDownloader>>(),
        hfToken,
        importConfig["LibriSpeechSplit"] ?? "train.clean.100"));

builder.Services.AddSingleton<IDatasetDownloader>(sp =>
    new VoxPopuliDownloader(
        sp.GetRequiredService<IHttpClientFactory>().CreateClient(),
        sp.GetRequiredService<IMelTransform>(),
        sp.GetRequiredService<ILogger<VoxPopuliDownloader>>(),
        hfToken));

builder.Services.AddSingleton<IDatasetDownloader>(sp =>
    new PeoplesSpeechDownloader(
        sp.GetRequiredService<IHttpClientFactory>().CreateClient(),
        sp.GetRequiredService<IMelTransform>(),
        sp.GetRequiredService<ILogger<PeoplesSpeechDownloader>>(),
        hfToken));

builder.Services.AddHostedService<Worker>();

var host = builder.Build();
host.Run();
