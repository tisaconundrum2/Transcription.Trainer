using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace Transcription.Trainer.Migrations
{
    /// <inheritdoc />
    public partial class AddDatasetToSamples : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<string>(
                name: "dataset",
                table: "samples",
                type: "text",
                nullable: true);

            migrationBuilder.Sql("UPDATE samples SET dataset = 'fetchit-transcriptions' WHERE dataset IS NULL");
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "dataset",
                table: "samples");
        }
    }
}
