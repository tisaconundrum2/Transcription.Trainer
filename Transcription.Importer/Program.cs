using Microsoft.EntityFrameworkCore;
using Transcription.Importer;
using Transcription.Trainer.Data;

var builder = Host.CreateApplicationBuilder(args);

builder.Services.AddDbContext<MelShardsContext>(options =>
    options.UseNpgsql(builder.Configuration.GetConnectionString("DefaultConnection")));

builder.Services.AddHostedService<Worker>();

var host = builder.Build();
host.Run();
