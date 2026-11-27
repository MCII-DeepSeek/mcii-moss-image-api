#!/usr/bin/env bash
# Supervisor 托管的主进程：权重检查 → ComfyUI → OpenAI 网关 →（可选）隧道。
# 任何一环挂掉就整体退出，让 Supervisor 重启，避免半死不活。
set -euo pipefail

. /venv/main/bin/activate 2>/dev/null || true

COMFY_DIR="${COMFY_DIR:-/opt/ComfyUI}"
MODEL_DIR="${MOSS_MODEL_DIR:-/models}"
COMFY_PORT="${COMFY_PORT:-8188}"
API_PORT="${MOSS_PORT:-8000}"
LOG_DIR="${MOSS_LOG_DIR:-/var/log/moss}"
mkdir -p "$LOG_DIR"

log() { printf '[moss %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# 只允许一个 start-all 在跑：旧的没退出就等下一轮，避免两套 ComfyUI/网关/隧道互相抢端口
# 用 PID 文件而不是 flock：flock 的文件描述符会被子进程（ComfyUI/网关/隧道）继承，
# 父进程退出后锁仍被占着，导致自愈循环永远进不来、服务挂了也没人重启。
LOCK_PID="$LOG_DIR/start-all.pid"
if [[ -f "$LOCK_PID" ]]; then
  OLD_PID="$(cat "$LOCK_PID" 2>/dev/null || true)"
  if [[ -n "${OLD_PID:-}" ]] && kill -0 "$OLD_PID" 2>/dev/null \
     && tr '\0' ' ' <"/proc/$OLD_PID/cmdline" 2>/dev/null | grep -q 'start-all'; then
    log "已有 start-all 在跑（pid=$OLD_PID），退出本次"
    exit 0
  fi
  log "清理失效的锁（旧 pid=${OLD_PID:-空}）"
fi
echo $$ > "$LOCK_PID"


if [[ "${MOSS_SKIP_DOWNLOAD:-0}" != "1" ]]; then
  log "检查权重（缺失才下载）"
  python3 /opt/moss/scripts/download_models.py || log "权重检查未完全成功，继续启动"
else
  log "MOSS_SKIP_DOWNLOAD=1，跳过权重检查"
fi

log "启动 ComfyUI :${COMFY_PORT}"
# 绝不能用 --highvram：它把权重永久钉在显存里，24G 卡会吃到 23.6G，
# 采样时连几十 MB 都分配不出来，小尺寸也 OOM（实测连 560x560 都失败）。
# 保持默认（用完卸载到内存）+ 预留 4G 余量，给采样峰值留出空间。
VRAM_HEADROOM="${MOSS_VRAM_HEADROOM:-4}"

# --disable-dynamic-vram 是必须的：默认会启用 comfy_aimdo 的 VBAR，
# 它按「模型大小 ×10」预留虚拟地址（TE 9.75G → 97.5G），
# 而 Vast 部分容器把 ulimit -v 锁在 25G，直接 VBAR allocation failed。
EXTRA_ARGS="--disable-dynamic-vram"

# ulimit -v 小于权重总量时，safetensors 的 mmap 会报
# "unable to mmap N bytes: Cannot allocate memory (12)"，此时退到普通读取。
VM_LIMIT_KB=$(ulimit -v)
if [ "$VM_LIMIT_KB" != "unlimited" ]; then
  # 文本编码器 9.75G + DiT 5.4G + Python/CUDA 开销，保守按 24G 判
  if [ "$VM_LIMIT_KB" -lt 25165824 ]; then
    log "检测到 ulimit -v=${VM_LIMIT_KB}KB（<24G），启用 --disable-mmap 兜底"
    EXTRA_ARGS="$EXTRA_ARGS --disable-mmap"
  fi
fi

python3 "$COMFY_DIR/main.py" \
  --listen 127.0.0.1 --port "$COMFY_PORT" \
  --disable-auto-launch --preview-method none \
  --vram-headroom "$VRAM_HEADROOM" \
  $EXTRA_ARGS \
  >"$LOG_DIR/comfyui.log" 2>&1 &
COMFY_PID=$!

trap 'kill $COMFY_PID ${API_PID:-} 2>/dev/null || true' TERM INT

log "等 ComfyUI 就绪（首次加载权重可能要几分钟）"
READY=0
for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${COMFY_PORT}/system_stats" >/dev/null 2>&1; then
    READY=1; break
  fi
  if ! kill -0 "$COMFY_PID" 2>/dev/null; then
    log "ComfyUI 退出，日志尾部："; tail -n 60 "$LOG_DIR/comfyui.log" || true; exit 1
  fi
  sleep 5
done
if [[ "$READY" != "1" ]]; then
  log "ComfyUI 15 分钟未就绪"; tail -n 80 "$LOG_DIR/comfyui.log" || true; exit 1
fi
log "ComfyUI 就绪"

log "启动 OpenAI 网关 :${API_PORT}"
python3 /opt/moss/app/server.py \
  --host "${MOSS_HOST:-127.0.0.1}" --port "$API_PORT" \
  --comfy "http://127.0.0.1:${COMFY_PORT}" \
  --comfy-input "${COMFY_DIR}/input" \
  >"$LOG_DIR/api.log" 2>&1 &
API_PID=$!

# 可选：反向隧道（MOSS_TUNNEL_HOST 给了才建）
if [[ -n "${MOSS_TUNNEL_HOST:-}" ]]; then
  KEY_PATH="${MOSS_SSH_KEY:-/root/.ssh/moss_tunnel_key}"
  if [[ -n "${MOSS_TUNNEL_KEY_B64:-}" ]]; then
    mkdir -p "$(dirname "$KEY_PATH")"
    printf '%s' "$MOSS_TUNNEL_KEY_B64" | base64 -d > "$KEY_PATH"
    chmod 600 "$KEY_PATH"
    log "已写入隧道私钥"
  fi
  pkill -f 'moss/scripts/tunnel[.]sh' 2>/dev/null || true
  if [[ -f "$KEY_PATH" ]]; then
    MOSS_ORANGE_HOST="$MOSS_TUNNEL_HOST" \
    MOSS_ORANGE_SSH_PORT="${MOSS_TUNNEL_PORT:-22}" \
    MOSS_ORANGE_USER="${MOSS_TUNNEL_USER:-root}" \
    MOSS_REMOTE_PORT="${MOSS_TUNNEL_REMOTE_PORT:-18010}" \
    MOSS_BIND="${MOSS_TUNNEL_BIND:-127.0.0.1}" \
    MOSS_LOCAL_PORT="$API_PORT" \
    MOSS_SSH_KEY="$KEY_PATH" \
      bash /opt/moss/scripts/tunnel.sh >>"$LOG_DIR/tunnel.log" 2>&1 &
    log "隧道守护已启动 → ${MOSS_TUNNEL_HOST}"
  else
    log "MOSS_TUNNEL_HOST 已设但没有私钥，跳过隧道"
  fi
fi

log "服务就绪：http://127.0.0.1:${API_PORT}/healthz"
wait -n "$COMFY_PID" "$API_PID"
log "有子进程退出，整体重启"
exit 1
