using BepInEx.Logging;
using CupheadRLPlugin.Models.PlayerState;

namespace CupheadRLPlugin.Collectors.PlayerCollector
{
    public class PlayerCollector
    {
        private LevelPlayerController? _player;
        private readonly ManualLogSource _logger;

        // Unity's overloaded == also catches destroyed objects left over from a previous scene.
        public bool Ready => _player != null && _player.motor != null;

        public PlayerCollector(ManualLogSource logger)
        {
            _logger = logger;
        }

        public void TryInitialize()
        {
            if (Ready) return;
            _player = PlayerManager.GetPlayer<LevelPlayerController>(PlayerId.PlayerOne);
            if (Ready) _logger.LogInfo("[PlayerCollector] LevelPlayerController found");
        }

        public void Collect(PlayerState state)
        {
            if (!Ready) return;

            var stats = _player!.stats;
            var motor = _player.motor;
            var position = _player.transform.position;

            state.HP = stats.Health;
            state.HPMax = stats.HealthMax;
            state.Dead = _player.IsDead;
            state.PosX = position.x;
            state.PosY = position.y;
            state.SuperMeter = stats.SuperMeter;
            state.SuperMeterMax = stats.SuperMeterMax;

            state.Hit = motor.IsHit;
            state.Dashing = motor.Dashing;
            state.DashDirection = motor.DashDirection;
            state.Grounded = motor.Grounded;
            state.Ducking = motor.Ducking;
            state.Locked = motor.Locked;
            state.Parrying = motor.Parrying;
            state.LookDirectionX = motor.LookDirection.x.Value;
            state.LookDirectionY = motor.LookDirection.y.Value;
            state.MoveDirectionX = motor.MoveDirection.x.Value;
            state.MoveDirectionY = motor.MoveDirection.y.Value;
        }

        public void Reset()
        {
            _player = null;
        }
    }
}
