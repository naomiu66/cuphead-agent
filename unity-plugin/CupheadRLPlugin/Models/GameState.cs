namespace CupheadRLPlugin.Models.GameState
{
    public class GameState
    {
        public long Id { get; set; } = 0;
        public int Frame { get; set; } = 0;
        public PlayerState.PlayerState playerState { get; set; } = new();
        public ImageState.ImageState imageState { get; set; } = new();
        public LevelState.LevelState levelState { get; set; } = new();
        public EntitiesState.EntitiesState entitiesState { get; set; } = new();
    }
}
