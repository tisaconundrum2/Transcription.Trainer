using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class AddCheckpointIndexes : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.Sql("CREATE INDEX IF NOT EXISTS idx_checkpoints_run_best ON checkpoints (training_run_id, is_best) WHERE is_best = true;");
            migrationBuilder.Sql("CREATE INDEX IF NOT EXISTS idx_checkpoints_run_created ON checkpoints (training_run_id, created_at);");
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropIndex(
                name: "idx_checkpoints_run_best",
                table: "checkpoints");

            migrationBuilder.DropIndex(
                name: "idx_checkpoints_run_created",
                table: "checkpoints");
        }
    }
}
