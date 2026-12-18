using System.Collections.Generic;
using CupheadRLPlugin.Models.EntitiesState;
using UnityEngine;

namespace CupheadRLPlugin.Collectors.EntityCollector
{
    // Everything that can hurt the player: the game dispatches player collisions by the "Enemy" and
    // "EnemyProjectile" tags (AbstractCollidableObject), so those tags are the ground truth for hazards.
    // Runs once per observation, not per frame.
    public class EntityCollector
    {
        private const string EnemyTag = "Enemy";
        private const string ProjectileTag = "EnemyProjectile";

        private readonly int _maxEntities;
        private readonly List<Collider2D> _colliders = new List<Collider2D>();
        private Dictionary<int, Vector2> _previous = new Dictionary<int, Vector2>();
        private Dictionary<int, Vector2> _current = new Dictionary<int, Vector2>();
        private int _previousFrame = -1;

        public EntityCollector(int maxEntities)
        {
            _maxEntities = maxEntities;
        }

        public void Reset()
        {
            _previous.Clear();
            _current.Clear();
            _previousFrame = -1;
        }

        public void Collect(EntitiesState state, Vector2 player, int frame, float frameTime)
        {
            var items = state.Items;
            items.Clear();
            _current.Clear();

            float elapsed = _previousFrame >= 0 && frame > _previousFrame ? (frame - _previousFrame) * frameTime : 0f;
            Add(items, EnemyTag, Entity.KindEnemy, player, elapsed);
            Add(items, ProjectileTag, Entity.KindProjectile, player, elapsed);

            items.Sort((a, b) => a.Distance.CompareTo(b.Distance));
            if (items.Count > _maxEntities) items.RemoveRange(_maxEntities, items.Count - _maxEntities);

            var swap = _previous;
            _previous = _current;
            _current = swap;
            _previousFrame = frame;
        }

        private void Add(List<Entity> items, string tag, byte kind, Vector2 player, float elapsed)
        {
            GameObject[] objects;
            try { objects = GameObject.FindGameObjectsWithTag(tag); }
            catch (UnityException) { return; } // tag not defined in this build

            foreach (var go in objects)
            {
                _colliders.Clear();
                go.GetComponents(_colliders);
                if (_colliders.Count == 0) continue;

                bool harmful = false;
                Bounds bounds = default;
                bool any = false;
                foreach (var col in _colliders)
                {
                    if (!col.enabled) continue;
                    if (!any) { bounds = col.bounds; any = true; }
                    else bounds.Encapsulate(col.bounds);
                    harmful = true;
                }
                if (!any) bounds = _colliders[0].bounds;

                var center = (Vector2)bounds.center;
                var id = go.GetInstanceID();
                _current[id] = center;

                var velocity = Vector2.zero;
                Vector2 prev;
                if (elapsed > 0f && _previous.TryGetValue(id, out prev))
                    velocity = (center - prev) / elapsed;

                var projectile = kind == Entity.KindProjectile ? go.GetComponent<AbstractProjectile>() : null;
                float dx = Mathf.Max(Mathf.Abs(player.x - center.x) - bounds.extents.x, 0f);
                float dy = Mathf.Max(Mathf.Abs(player.y - center.y) - bounds.extents.y, 0f);

                items.Add(new Entity
                {
                    Kind = kind,
                    Parryable = projectile != null && projectile.CanParry,
                    Harmful = harmful,
                    CenterX = center.x,
                    CenterY = center.y,
                    HalfWidth = bounds.extents.x,
                    HalfHeight = bounds.extents.y,
                    VelocityX = velocity.x,
                    VelocityY = velocity.y,
                    Distance = dx * dx + dy * dy,
                });
            }
        }
    }
}
