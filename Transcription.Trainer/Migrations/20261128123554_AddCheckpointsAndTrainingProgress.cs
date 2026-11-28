using System;
using System.Collections.Generic;
using Microsoft.EntityFrameworkCore.Migrations;
using Npgsql.EntityFrameworkCore.PostgreSQL.Metadata;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class AddCheckpointsAndTrainingProgress : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            // Existing tables (samples, shards, training_runs) already in DB — only add new columns/tables

            migrationBuilder.AddColumn<DateTime>(
                name: "completed_at",
                table: "training_runs",
                type: "timestamp with time zone",
                nullable: true);

            migrationBuilder.AddColumn<int>(
                name: "current_epoch",
                table: "training_runs",
                type: "integer",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "best_loss",
                table: "training_runs",
                type: "double precision",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "status",
                table: "training_runs",
                type: "text",
                nullable: true);

            migrationBuilder.CreateTable(
                name: "checkpoints",
                columns: table => new
                {
                    id = table.Column<int>(type: "integer", nullable: false)
                        .Annotation("Npgsql:ValueGenerationStrategy", NpgsqlValueGenerationStrategy.IdentityByDefaultColumn),
                    training_run_id = table.Column<int>(type: "integer", nullable: false),
                    epoch = table.Column<int>(type: "integer", nullable: false),
                    train_loss = table.Column<double>(type: "double precision", nullable: false),
                    learning_rate = table.Column<double>(type: "double precision", nullable: false),
                    batches_trained = table.Column<int>(type: "integer", nullable: false),
                    samples_trained = table.Column<int>(type: "integer", nullable: false),
                    model_path = table.Column<string>(type: "text", nullable: false),
                    optimizer_path = table.Column<string>(type: "text", nullable: false),
                    onnx_path = table.Column<string>(type: "text", nullable: true),
                    is_best = table.Column<bool>(type: "boolean", nullable: false),
                    created_at = table.Column<DateTime>(type: "timestamp with time zone", nullable: false, defaultValueSql: "now()")
                },
                constraints: table =>
                {
                    table.PrimaryKey("checkpoints_pkey", x => x.id);
                    table.ForeignKey(
                        name: "FK_checkpoints_training_runs_training_run_id",
                        column: x => x.training_run_id,
                        principalTable: "training_runs",
                        principalColumn: "id",
                        onDelete: ReferentialAction.Cascade);
                });

            migrationBuilder.CreateIndex(
                name: "idx_checkpoints_run_epoch",
                table: "checkpoints",
                columns: new[] { "training_run_id", "epoch" },
                unique: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropTable(
                name: "checkpoints");

            migrationBuilder.DropColumn(name: "completed_at", table: "training_runs");
            migrationBuilder.DropColumn(name: "current_epoch", table: "training_runs");
            migrationBuilder.DropColumn(name: "best_loss", table: "training_runs");
            migrationBuilder.DropColumn(name: "status", table: "training_runs");
        }
    }
}
