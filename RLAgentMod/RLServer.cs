using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Logging;

namespace RLAgentMod
{
    public class RLServer
    {
        private readonly int _port;
        private TcpListener? _listener;
        private TcpClient? _client;
        private StreamReader? _reader;
        private StreamWriter? _writer;
        private readonly object _lock = new();

        public bool IsClientConnected => _client != null && _client.Connected;

        public RLServer(int port)
        {
            _port = port;
        }

        public void Start()
        {
            int retries = 5;
            while (retries-- > 0)
            {
                try
                {
                    _listener = new TcpListener(IPAddress.Loopback, _port);
                    _listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                    _listener.Start();
                    Log.Info($"[RLAgentMod] TCP Server listening on 127.0.0.1:{_port}");
                    return;
                }
                catch (Exception ex)
                {
                    Log.Error($"[RLAgentMod] Failed to start TCP Server on port {_port} (retries left: {retries}): {ex.Message}");
                    Thread.Sleep(1000);
                }
            }
        }

        public async Task WaitForClientAsync(CancellationToken ct = default)
        {
            if (_listener == null)
            {
                Start();
                if (_listener == null)
                {
                    Log.Error($"[RLAgentMod] Cannot wait for client on port {_port}: Listener is null!");
                    return;
                }
            }

            while (!ct.IsCancellationRequested)
            {
                try
                {
                    Log.Info($"[RLAgentMod] Waiting for Python RL client to connect on port {_port}...");
                    var client = await _listener.AcceptTcpClientAsync(ct);
                    client.NoDelay = true;

                    lock (_lock)
                    {
                        _client?.Close();
                        _client = client;
                        var stream = client.GetStream();
                        var utf8NoBom = new UTF8Encoding(false);
                        _reader = new StreamReader(stream, utf8NoBom);
                        _writer = new StreamWriter(stream, utf8NoBom) { AutoFlush = true };



                    }

                    Log.Info($"[RLAgentMod] Python RL client connected successfully on port {_port}!");
                    return;
                }
                catch (OperationCanceledException)
                {
                    return;
                }
                catch (Exception ex)
                {
                    Log.Warn($"[RLAgentMod] Error accepting client: {ex.Message}");
                    await Task.Delay(1000, ct);
                }
            }
        }

        public async Task<bool> SendStateAsync(ObservationState state)
        {
            lock (_lock)
            {
                if (_writer == null || !IsClientConnected)
                    return false;
            }

            try
            {
                string json = JsonSerializer.Serialize(state, new JsonSerializerOptions
                {
                    PropertyNamingPolicy = JsonNamingPolicy.CamelCase
                });
                await _writer.WriteLineAsync(json);
                return true;
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Error sending state: {ex.Message}");
                return false;
            }
        }

        public async Task<ActionRequest?> ReceiveActionAsync(CancellationToken ct = default)
        {
            lock (_lock)
            {
                if (_reader == null || !IsClientConnected)
                    return null;
            }

            try
            {
                string? line = await _reader.ReadLineAsync(ct);
                if (string.IsNullOrWhiteSpace(line))
                {
                    Log.Warn("[RLAgentMod] Client disconnected or sent empty action.");
                    return null;
                }

                return JsonSerializer.Deserialize<ActionRequest>(line, new JsonSerializerOptions
                {
                    PropertyNameCaseInsensitive = true
                });
            }
            catch (Exception ex)
            {
                Log.Warn($"[RLAgentMod] Error receiving action: {ex.Message}");
                return null;
            }
        }

        public void Stop()
        {
            lock (_lock)
            {
                _reader?.Dispose();
                _writer?.Dispose();
                _client?.Close();
                _listener?.Stop();
            }
        }
    }
}
