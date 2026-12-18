using System.IO;
using BepInEx.Logging;
using CupheadRLPlugin.Models.ImageState;
using UnityEngine;

namespace CupheadRLPlugin.Collectors.ImageCollector
{
    public class ImageCollector
    {
        // Cuphead is designed for 16:9; the level camera's orthographic size assumes it.
        private const float GameAspect = 16f / 9f;

        private readonly ManualLogSource _logger;
        private readonly int _width;
        private readonly int _height;
        private readonly string _debugFramePath;
        private bool _savedDebugFrame;

        private Camera? _camera;
        private RenderTexture? _renderTexture;
        private Texture2D? _texture;

        public bool Ready => _camera != null && _renderTexture != null && _texture != null;

        public ImageCollector(ManualLogSource logger, int width, int height, string debugFramePath)
        {
            _logger = logger;
            _width = width;
            _height = height;
            _debugFramePath = debugFramePath;
        }

        public void TryInitialize()
        {
            if (Ready) return;

            var cam = CupheadLevelCamera.Current != null ? CupheadLevelCamera.Current.camera : null;
            if (cam == null) return;
            _camera = cam;

            if (_renderTexture == null)
            {
                _renderTexture = new RenderTexture(_width, _height, 24, RenderTextureFormat.ARGB32);
                _renderTexture.Create();
            }
            if (_texture == null)
                _texture = new Texture2D(_width, _height, TextureFormat.RGB24, false);

            _logger.LogInfo($"[ImageCollector] Acquired camera: {_camera.name}");
        }

        public void Collect(ImageState state)
        {
            if (!Ready)
            {
                TryInitialize();
                if (!Ready) return;
            }

            var cam = _camera!;
            var previousTarget = cam.targetTexture;
            var previousRect = cam.rect;
            var previousActive = RenderTexture.active;

            // Cuphead cameras use clearFlags = Nothing, so clear the target ourselves.
            RenderTexture.active = _renderTexture;
            GL.Clear(true, true, Color.black);

            // Without this the square target forces aspect 1:1 and crops the sides of the arena,
            // and the letterbox rect (non-16:9 window / overscan) would shrink the image.
            cam.targetTexture = _renderTexture;
            cam.rect = new Rect(0f, 0f, 1f, 1f);
            cam.aspect = GameAspect;
            cam.Render();
            cam.ResetAspect();
            cam.rect = previousRect;
            cam.targetTexture = previousTarget;

            RenderTexture.active = _renderTexture;
            _texture!.ReadPixels(new Rect(0, 0, _width, _height), 0, 0, false);
            _texture.Apply(false);
            RenderTexture.active = previousActive;

            state.Update(_texture.GetRawTextureData());

            if (!_savedDebugFrame && _debugFramePath.Length > 0)
            {
                _savedDebugFrame = true;
                try
                {
                    File.WriteAllBytes(_debugFramePath, state.Pixels);
                    _logger.LogInfo($"[ImageCollector] Saved debug frame ({_width}x{_height}x{state.Channels}, top-down) to {_debugFramePath}");
                }
                catch (System.Exception e)
                {
                    _logger.LogWarning($"[ImageCollector] Could not save debug frame: {e.Message}");
                }
            }
        }

        public void Reset()
        {
            _camera = null;
        }

        public void Dispose()
        {
            if (_renderTexture != null)
            {
                _renderTexture.Release();
                _renderTexture = null;
            }
            _texture = null;
            _camera = null;
        }
    }
}
