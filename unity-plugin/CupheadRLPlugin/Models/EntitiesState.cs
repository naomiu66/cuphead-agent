using System.Collections.Generic;

namespace CupheadRLPlugin.Models.EntitiesState
{
    public struct Entity
    {
        public const byte KindEnemy = 0;       // tag "Enemy": boss bodies / parts, contact damage
        public const byte KindProjectile = 1;  // tag "EnemyProjectile": bullets and other hazards

        public byte Kind;
        public bool Parryable;
        public bool Harmful;                   // has an enabled collider right now
        public float CenterX, CenterY;         // collider bounds, world units
        public float HalfWidth, HalfHeight;
        public float VelocityX, VelocityY;     // world units per second, 0 on first sighting
        public float Distance;                 // player to bounds, used for sorting only
    }

    public class EntitiesState
    {
        public readonly List<Entity> Items = new List<Entity>();
    }
}
