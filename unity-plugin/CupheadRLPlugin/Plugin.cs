using System;
using System.Collections.Generic;
using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using CupheadRLPlugin.Collectors.EntityCollector;
using CupheadRLPlugin.Collectors.ImageCollector;
using CupheadRLPlugin.Collectors.LevelCollector;
using CupheadRLPlugin.Collectors.PlayerCollector;
using CupheadRLPlugin.Communication.Protocol;
using CupheadRLPlugin.Communication.TCPServer;
using CupheadRLPlugin.Input.InputBridge;
using CupheadRLPlugin.Models.GameState;
using HarmonyLib;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace CupheadRLPlugin.Plugin
{
    // Lockstep RL environment server.
    //   * While no client is connected the game runs normally with the real controller.
    //   * While a client is connected the game is frozen (timeScale 0) between commands and the
    //     virtual controller (InputBridge) replaces the real one.
    //   * step:  apply input, simulate exactly N game frames, freeze, send observation.
    //   * reset: (re)load the level, wait for "Ready? Wallop!" to finish, freeze, send observation.
    // With CaptureFramerate > 0 every simulated frame advances game time by exactly 1/CaptureFramerate s,
    // independent of real FPS, so the game runs as fast as it can render.
    [BepInPlugin("com.naomiu66.cupheadrl", "Cuphead RL", "0.1.0")]
    public class Plugin : BaseUnityPlugin
    {
        private enum Phase { Detached, Idle, Running, WaitingForLoader, Resetting }

        internal static new ManualLogSource Logger = null!;

        private ConfigEntry<int> _port = null!;
        private ConfigEntry<string> _level = null!;
        private ConfigEntry<bool> _loadLevelOnStart = null!;
        private ConfigEntry<int> _imageWidth = null!;
        private ConfigEntry<int> _imageHeight = null!;
        private ConfigEntry<int> _captureFramerate = null!;
        private ConfigEntry<int> _maxFps = null!;
        private ConfigEntry<float> _resetTimeout = null!;
        private ConfigEntry<string> _debugFramePath = null!;
        private ConfigEntry<bool> _renderObservationOnly = null!;
        private ConfigEntry<int> _commandWaitMs = null!;
        private ConfigEntry<int> _resetCaptureFramerate = null!;
        private ConfigEntry<int> _maxEntities = null!;
        private ConfigEntry<bool> _grayscale = null!;
        private int _width, _height, _channels;
        private int _resetFps;
        private int _portValue;
        private bool _observationOnly;
        private readonly List<Camera> _disabledCameras = new List<Camera>();

        private PlayerCollector _playerCollector = null!;
        private LevelCollector _levelCollector = null!;
        private ImageCollector _imageCollector = null!;
        private EntityCollector _entityCollector = null!;
        private TCPServer _server = null!;
        private Harmony _harmony = null!;
        private GameState _gameState = null!;

        private Levels _targetLevel;
        private string _targetSceneName = "";

        private Phase _phase = Phase.Detached;
        private int _generation;
        private int _stepsLeft;
        private int _runStartFrame;
        private bool _sceneLoaded;
        private float _resetStartTime;
        private int _resetStartFrame;
        private float _levelLoadedTime;
        private int _levelLoadedFrame;
        private bool _resetTimeoutLogged;

        private bool _startLoadDone;

        private int _savedTargetFrameRate;
        private int _savedVSyncCount;

        void Awake()
        {
            Logger = base.Logger;

            _port = Config.Bind("Server", "Port", 5000, "TCP port on 127.0.0.1 the RL client connects to.");
            _level = Config.Bind("Environment", "Level", nameof(Levels.Veggies),
                "Level loaded on reset, a name from the game's Levels enum (Veggies, Slime, Frogs, Flower, ...).");
            _loadLevelOnStart = Config.Bind("Environment", "LoadLevelOnStart", true,
                "Load the level as soon as the game has finished starting up, skipping the menus.");
            _imageWidth = Config.Bind("Observation", "ImageWidth", 128, "Observation image width in pixels.");
            _imageHeight = Config.Bind("Observation", "ImageHeight", 128, "Observation image height in pixels.");
            _captureFramerate = Config.Bind("Simulation", "CaptureFramerate", 60,
                "While a client is connected, each frame advances game time by 1/CaptureFramerate s (0 = real time).");
            _maxFps = Config.Bind("Simulation", "MaxFps", 0,
                "Frame rate cap while a client is connected (0 = uncapped, runs faster than real time).");
            _resetTimeout = Config.Bind("Environment", "ResetTimeoutSeconds", 60f,
                "Log a warning if a reset takes longer than this (real seconds).");
            _debugFramePath = Config.Bind("Debug", "DebugFramePath", "",
                "If set, the first captured observation image is written to this file as raw RGB (top-down).");
            _renderObservationOnly = Config.Bind("Simulation", "RenderObservationOnly", false,
                "While a client is connected, disable all game cameras and render only the observation image " +
                "(the game window stops updating). Much faster; gameplay is unaffected.");

            _commandWaitMs = Config.Bind("Simulation", "CommandWaitMs", 50,
                "How long a frame may block on the socket waiting for the next command (it returns as soon as one " +
                "arrives). Right after an observation this saves 1-2 idle frames per step; while idle it keeps the game " +
                "from spinning empty frames at full CPU. Set it above your policy's inference time per step (0 = off).");

            _resetCaptureFramerate = Config.Bind("Simulation", "ResetCaptureFramerate", 60,
                "CaptureFramerate used while a reset loads the level and plays the intro. Lower values take bigger " +
                "time steps, so the reset needs fewer frames (faster).");

            _grayscale = Config.Bind("Observation", "Grayscale", false,
                "Send a single luminance channel instead of RGB (3x less data).");
            _maxEntities = Config.Bind("Observation", "MaxEntities", 32,
                "Hazards (enemy bodies and projectiles) sent per observation, nearest to the player first.");

            // Per-instance overrides, so several game instances can share one config file:
            //   Cuphead.exe --cupheadrl-port 5001 --cupheadrl-render observation|full
            _portValue = _port.Value;
            _observationOnly = _renderObservationOnly.Value;
            _resetFps = _resetCaptureFramerate.Value;
            _width = _imageWidth.Value;
            _height = _imageHeight.Value;
            _channels = _grayscale.Value ? 1 : 3;
            ParseCommandLine();

            _targetLevel = ParseLevel(_level.Value);
            _targetSceneName = LevelProperties.GetLevelScene(_targetLevel).ToString();

            _gameState = new GameState { imageState = new Models.ImageState.ImageState(_width, _height, _channels) };
            _playerCollector = new PlayerCollector(Logger);
            _levelCollector = new LevelCollector();
            _entityCollector = new EntityCollector(Math.Max(0, _maxEntities.Value));
            _imageCollector = new ImageCollector(Logger, _width, _height, _debugFramePath.Value);

            _harmony = new Harmony("com.naomiu66.cupheadrl.input");
            _harmony.PatchAll(typeof(Plugin).Assembly);

            SceneManager.sceneLoaded += OnSceneLoaded;
            _server = new TCPServer(_portValue, Logger, _width, _height, _channels);

            Logger.LogInfo($"[Plugin] Level {_targetLevel} (scene {_targetSceneName}), image {_width}x{_height}x{_channels}, " +
                           $"render {(_observationOnly ? "observation only" : "full")}");
            _startLoadDone = !_loadLevelOnStart.Value;
        }

        // The startup scene loads fonts, asset bundles and calls Cuphead.Init(); loading a level
        // before it finishes throws FontLoader KeyNotFoundExceptions and leaves the HUD broken.
        private static bool GameInitialized
        {
            get
            {
                var name = SceneManager.GetActiveScene().name;
                return !string.IsNullOrEmpty(name) && name != nameof(Scenes.scene_start);
            }
        }

        private void ParseCommandLine()
        {
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length; i++)
            {
                var key = args[i].ToLowerInvariant();
                if (key == "--cupheadrl-gray") { _channels = 1; continue; }
                if (i + 1 >= args.Length) break;
                var value = args[i + 1].ToLowerInvariant();
                if (key == "--cupheadrl-image")
                {
                    // --cupheadrl-image 84x84
                    var parts = value.Split('x');
                    try
                    {
                        if (parts.Length != 2) throw new FormatException();
                        _width = Math.Max(8, int.Parse(parts[0]));
                        _height = Math.Max(8, int.Parse(parts[1]));
                    }
                    catch (FormatException) { Logger.LogError($"[Plugin] Bad --cupheadrl-image '{value}', expected WxH"); }
                }
                if (key == "--cupheadrl-port")
                {
                    try { _portValue = int.Parse(value); }
                    catch (FormatException) { Logger.LogError($"[Plugin] Bad --cupheadrl-port '{value}'"); }
                }
                else if (key == "--cupheadrl-reset-fps")
                {
                    try { _resetFps = int.Parse(value); }
                    catch (FormatException) { Logger.LogError($"[Plugin] Bad --cupheadrl-reset-fps '{value}'"); }
                }
                else if (key == "--cupheadrl-render")
                {
                    _observationOnly = value == "observation";
                }
            }
        }

        private Levels ParseLevel(string name)
        {
            try
            {
                return (Levels)Enum.Parse(typeof(Levels), name, true);
            }
            catch (ArgumentException)
            {
                Logger.LogError($"[Plugin] Unknown level '{name}', falling back to Veggies");
                return Levels.Veggies;
            }
        }

        private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            if (scene.name == _targetSceneName) _sceneLoaded = true;
        }

        void Update()
        {
            _server.Poll();

            if (!_startLoadDone && GameInitialized && !SceneLoader.CurrentlyLoading)
            {
                _startLoadDone = true;
                if (_phase == Phase.Detached) SceneLoader.LoadLevel(_targetLevel, SceneLoader.Transition.None);
            }

            if (!_server.Ready)
            {
                if (_phase != Phase.Detached) Detach();
                return;
            }
            // Never freeze or take over the game during its startup scene; queued commands wait until it's done.
            if (!GameInitialized) return;
            if (_phase == Phase.Detached || _server.Generation != _generation)
                Attach(_server.Generation);

            ApplyFrameSettings();
            if (_observationOnly) DisableCameras();
            InputBridge.Tick();

            switch (_phase)
            {
                case Phase.Idle:
                    Time.timeScale = 0f;
                    // Sleep on the socket instead of spinning empty frames at uncapped FPS while the agent is busy
                    // (learner-bound training, PPO updates). Returns as soon as a command arrives: no added latency.
                    _server.WaitForCommand(_commandWaitMs.Value);
                    if (_server.TryDequeue(out var cmd)) HandleCommand(cmd);
                    break;

                case Phase.WaitingForLoader:
                    if (SceneLoader.CurrentlyLoading || !GameInitialized) { CheckResetTimeout(); break; }
                    _startLoadDone = true;
                    _sceneLoaded = false;
                    SceneLoader.LoadLevel(_targetLevel, SceneLoader.Transition.None);
                    _phase = Phase.Resetting;
                    break;

                case Phase.Resetting:
                    if (_levelLoadedFrame < 0 && _sceneLoaded && Level.Current != null)
                    {
                        _levelLoadedFrame = Time.frameCount;
                        _levelLoadedTime = Time.realtimeSinceStartup;
                    }
                    if (!ResetFinished()) { CheckResetTimeout(); break; }
                    Logger.LogDebug($"[Plugin] Reset: load {_levelLoadedFrame - _resetStartFrame} frames " +
                                    $"{_levelLoadedTime - _resetStartTime:F2}s, intro {Time.frameCount - _levelLoadedFrame} frames " +
                                    $"{Time.realtimeSinceStartup - _levelLoadedTime:F2}s");
                    Time.timeScale = 0f;
                    _gameState.Id = 0;
                    _gameState.Frame = 0;
                    SendObservation();
                    break;
            }
        }

        void LateUpdate()
        {
            // Frames after _runStartFrame are the ones simulated with timeScale 1 for the current step.
            if (_phase != Phase.Running || Time.frameCount <= _runStartFrame) return;

            _gameState.Frame++;
            _stepsLeft--;

            _playerCollector.Collect(_gameState.playerState);
            _levelCollector.Collect(_gameState.levelState);
            bool terminal = _gameState.playerState.Dead || _gameState.levelState.Ending;

            if (_stepsLeft <= 0 || terminal)
            {
                Time.timeScale = 0f;
                SendObservation();
                if (_phase != Phase.Idle) return;

                // Start the next step in this same frame if the client answers quickly.
                _server.WaitForCommand(_commandWaitMs.Value);
                if (_server.TryDequeue(out var next)) HandleCommand(next);
            }
        }

        private void HandleCommand(ActionCommand cmd)
        {
            switch (cmd.Type)
            {
                case ActionCommand.Reset:
                    InputBridge.ReleaseAll();
                    _playerCollector.Reset();
                    _imageCollector.Reset();
                    _entityCollector.Reset();
                    _resetStartTime = Time.realtimeSinceStartup;
                    _resetStartFrame = Time.frameCount;
                    _levelLoadedFrame = -1;
                    _resetTimeoutLogged = false;
                    Time.timeScale = 1f;
                    _phase = Phase.WaitingForLoader;
                    break;

                case ActionCommand.Step:
                    if (!_playerCollector.Ready || !_imageCollector.Ready)
                    {
                        // No level/player yet (e.g. step before the first reset): answer immediately
                        // so the client does not hang, the observation shows nothing is ready.
                        Logger.LogWarning("[Plugin] Step received before the level is ready, send reset first");
                        _playerCollector.TryInitialize();
                        _imageCollector.TryInitialize();
                        SendObservation();
                        break;
                    }
                    InputBridge.Queue(cmd.H, cmd.V, cmd.Buttons);
                    _stepsLeft = Math.Max(1, (int)cmd.Frames);
                    _runStartFrame = Time.frameCount;
                    Time.timeScale = 1f;
                    _phase = Phase.Running;
                    break;
            }
        }

        private bool ResetFinished()
        {
            if (!_sceneLoaded || SceneLoader.CurrentlyLoading || !_levelCollector.Started) return false;
            _playerCollector.TryInitialize();
            _imageCollector.TryInitialize();
            return _playerCollector.Ready && _imageCollector.Ready;
        }

        private void CheckResetTimeout()
        {
            if (_resetTimeoutLogged || Time.realtimeSinceStartup - _resetStartTime < _resetTimeout.Value) return;
            _resetTimeoutLogged = true;
            Logger.LogWarning($"[Plugin] Reset is taking more than {_resetTimeout.Value}s: phase={_phase}, " +
                              $"loading={SceneLoader.CurrentlyLoading}, sceneLoaded={_sceneLoaded}, " +
                              $"levelStarted={_levelCollector.Started}, player={_playerCollector.Ready}, image={_imageCollector.Ready}");
        }

        private void SendObservation()
        {
            _playerCollector.Collect(_gameState.playerState);
            _levelCollector.Collect(_gameState.levelState);
            _imageCollector.Collect(_gameState.imageState);
            var p = _gameState.playerState;
            float frameTime = _captureFramerate.Value > 0 ? 1f / _captureFramerate.Value : Time.deltaTime;
            _entityCollector.Collect(_gameState.entitiesState, new Vector2(p.PosX, p.PosY), _gameState.Frame, frameTime);

            _phase = Phase.Idle;
            if (_server.Send(_gameState)) _gameState.Id++;
            else Detach();
        }

        private void Attach(int generation)
        {
            _generation = generation;
            _savedTargetFrameRate = Application.targetFrameRate;
            _savedVSyncCount = QualitySettings.vSyncCount;

            InputBridge.ReleaseAll();
            InputBridge.Active = true;
            ApplyFrameSettings();
            Time.timeScale = 0f;
            _phase = Phase.Idle;
            Logger.LogInfo("[Plugin] Agent attached, game is now driven by the client");
        }

        // Re-applied every frame: Level.Awake resets Application.targetFrameRate to 60 on every level load.
        private void ApplyFrameSettings()
        {
            bool resetting = _phase == Phase.Resetting || _phase == Phase.WaitingForLoader;
            int capture = Math.Max(0, resetting ? _resetFps : _captureFramerate.Value);
            int target = _maxFps.Value > 0 ? _maxFps.Value : -1;
            if (Time.captureFramerate != capture) Time.captureFramerate = capture;
            if (QualitySettings.vSyncCount != 0) QualitySettings.vSyncCount = 0;
            if (Application.targetFrameRate != target) Application.targetFrameRate = target;
            // Unity pauses unfocused windows otherwise, which stalls every instance but one.
            if (!Application.runInBackground) Application.runInBackground = true;
        }

        // Camera.allCameras only lists enabled cameras; checked every frame because a level reload creates new ones.
        // ImageCollector renders the (disabled) level camera manually, which still works.
        private void DisableCameras()
        {
            foreach (var cam in Camera.allCameras)
            {
                cam.enabled = false;
                _disabledCameras.Add(cam);
            }
        }

        private void RestoreCameras()
        {
            foreach (var cam in _disabledCameras)
                if (cam != null) cam.enabled = true;
            _disabledCameras.Clear();
        }

        private void Detach()
        {
            InputBridge.ReleaseAll();
            InputBridge.Active = false;
            RestoreCameras();
            Time.captureFramerate = 0;
            Time.timeScale = 1f;
            if (_phase != Phase.Detached)
            {
                QualitySettings.vSyncCount = _savedVSyncCount;
                Application.targetFrameRate = _savedTargetFrameRate;
                Logger.LogInfo("[Plugin] Agent detached, game runs normally");
            }
            _phase = Phase.Detached;
        }

        void OnDestroy()
        {
            Detach();
            SceneManager.sceneLoaded -= OnSceneLoaded;
            _harmony?.UnpatchSelf();
            _imageCollector.Dispose();
            _server.Stop();
        }
    }
}
