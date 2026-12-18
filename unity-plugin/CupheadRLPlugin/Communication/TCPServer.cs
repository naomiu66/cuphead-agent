using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using BepInEx.Logging;
using CupheadRLPlugin.Communication.Protocol;
using CupheadRLPlugin.Models.GameState;

namespace CupheadRLPlugin.Communication.TCPServer
{
    // Single-client TCP server polled from the Unity main thread once per frame (no background threads:
    // a blocking accept thread never ran under the game's Mono 2.0 runtime). The protocol is lockstep,
    // so polling once per frame costs at most one frame of latency per command.
    // A new connection replaces the current one, so a crashed/hung trainer never locks the game.
    public class TCPServer
    {
        private readonly TcpListener _listener;
        private readonly ManualLogSource _logger;
        private readonly byte[] _hello;
        private readonly byte[] _recvBuf = new byte[ActionCommand.Size];
        private readonly Queue<ActionCommand> _queue = new Queue<ActionCommand>();
        private Socket? _client;
        private int _recvCount;

        public bool Ready => _client != null;

        // Increments on every new connection, so the plugin can drop state left from a previous client.
        public int Generation { get; private set; }

        public TCPServer(int port, ManualLogSource logger, int imageWidth, int imageHeight, int imageChannels)
        {
            _logger = logger;
            _hello = Protocol.Protocol.Hello(imageWidth, imageHeight, imageChannels);
            _listener = new TcpListener(IPAddress.Loopback, port);
            _listener.Start();
            _logger.LogInfo($"[TCPServer] Listening on 127.0.0.1:{port}");
        }

        // Accept pending connections and read any complete commands. Call once per frame.
        public void Poll()
        {
            try
            {
                if (_listener.Pending()) Accept();
            }
            catch (Exception e)
            {
                _logger.LogWarning($"[TCPServer] Accept failed: {e.Message}");
            }

            if (_client == null) return;
            try
            {
                while (true)
                {
                    if (_client.Available == 0)
                    {
                        // Readable with nothing to read means the peer closed the connection.
                        if (_client.Poll(0, SelectMode.SelectRead) && _client.Available == 0)
                            Disconnect("closed by client");
                        return;
                    }

                    int n = _client.Receive(_recvBuf, _recvCount, ActionCommand.Size - _recvCount, SocketFlags.None);
                    if (n <= 0) { Disconnect("closed by client"); return; }
                    _recvCount += n;
                    if (_recvCount < ActionCommand.Size) continue;

                    _recvCount = 0;
                    var cmd = ActionCommand.Parse(_recvBuf);
                    if (cmd.Type != ActionCommand.Step && cmd.Type != ActionCommand.Reset)
                        _logger.LogWarning($"[TCPServer] Ignoring unknown command type {cmd.Type}");
                    else if (cmd.H < -1 || cmd.H > 1 || cmd.V < -1 || cmd.V > 1)
                        _logger.LogWarning("[TCPServer] Ignoring command with invalid movement axes");
                    else
                        _queue.Enqueue(cmd);
                }
            }
            catch (Exception e)
            {
                Disconnect(e.Message);
            }
        }

        private void Accept()
        {
            var socket = _listener.AcceptSocket();
            if (_client != null) Disconnect("replaced by a new connection");

            socket.NoDelay = true;
            socket.Blocking = true;
            SendAll(socket, _hello);

            _client = socket;
            _recvCount = 0;
            _queue.Clear();
            Generation++;
            _logger.LogInfo("[TCPServer] Client connected");
        }

        private void Disconnect(string reason)
        {
            if (_client == null) return;
            try { _client.Close(); } catch { }
            _client = null;
            _queue.Clear();
            _logger.LogInfo($"[TCPServer] Client disconnected ({reason})");
        }

        // Block up to timeoutMs for the next command (the client usually answers within a millisecond).
        // Lets the plugin start simulating on the very next frame instead of idling one frame first.
        public void WaitForCommand(int timeoutMs)
        {
            if (_client == null || _queue.Count > 0 || timeoutMs <= 0) return;
            try
            {
                if (_client.Poll(timeoutMs * 1000, SelectMode.SelectRead)) Poll();
            }
            catch (Exception e)
            {
                Disconnect(e.Message);
            }
        }

        public bool TryDequeue(out ActionCommand cmd)
        {
            if (_queue.Count > 0) { cmd = _queue.Dequeue(); return true; }
            cmd = default;
            return false;
        }

        public bool Send(GameState state)
        {
            if (_client == null) return false;
            try
            {
                SendAll(_client, Protocol.Protocol.Observation(state));
                return true;
            }
            catch (Exception e)
            {
                Disconnect($"send failed: {e.Message}");
                return false;
            }
        }

        private static void SendAll(Socket socket, byte[] data)
        {
            int off = 0;
            while (off < data.Length)
            {
                int n = socket.Send(data, off, data.Length - off, SocketFlags.None);
                if (n <= 0) throw new SocketException((int)SocketError.ConnectionReset);
                off += n;
            }
        }

        public void Stop()
        {
            Disconnect("server stopped");
            _listener.Stop();
        }
    }
}
