#!/usr/bin/env python3
"""TCP服务器 - JSON协议版本"""
import socket
import json
import sys
from datetime import datetime

# 存储会话信息
sessions = {}

def log(msg):
    """带时间戳的日志"""
    timestamp = datetime.now().strftime('%H:%M:%S')
    print(f'[{timestamp}] {msg}', flush=True)

def handle_setting(request):
    """处理setting阶段"""
    session_id = request.get('session_id')
    room_id = request.get('room_id')
    robot_id = request.get('robot_id')
    
    log(f'Setting请求: session={session_id}, room={room_id}, robot={robot_id}')
    
    # 验证必需字段
    if not all([session_id, room_id, robot_id]):
        return {
            "session_id": session_id,
            "result": "error",
            "error_msg": "缺少必需参数"
        }
    
    # 保存会话信息
    sessions[session_id] = {
        "room_id": room_id,
        "robot_id": robot_id,
        "created_at": datetime.now().isoformat()
    }
    
    log(f'✓ Setting成功，会话已创建')
    
    return {
        "session_id": session_id,
        "result": "success"
    }

def handle_chat(request):
    """处理chat阶段"""
    session_id = request.get('session_id')
    msg = request.get('msg')
    msg_id = request.get('msgId')
    
    log(f'Chat请求: session={session_id}, msg="{msg}", msgId={msg_id}')
    
    # 验证会话是否存在
    if session_id not in sessions:
        return {
            "session_id": session_id,
            "result": "error",
            "msgId": msg_id,
            "error_msg": "会话不存在，请先执行setting"
        }
    
    # 验证必需字段
    if not msg or not msg_id:
        return {
            "session_id": session_id,
            "result": "error",
            "msgId": msg_id,
            "error_msg": "缺少msg或msgId参数"
        }
    
    # 模拟AI回复（实际应用中这里调用AI模型）
    ai_responses = {
        "你好": "你好，我是狗子！",
        "你叫什么名字": "我叫狗子，很高兴认识你！",
        "你叫什么名字？": "我叫狗子，很高兴认识你！",
        "今天天气怎么样": "今天天气不错哦，适合出去玩！",
        "今天天气怎么样？": "今天天气不错哦，适合出去玩！"
    }
    
    # 获取AI回复，如果没有匹配则返回默认回复
    ai_reply = ai_responses.get(msg, f'收到你的消息：{msg}')
    
    log(f'✓ Chat响应: "{ai_reply}"')
    
    return {
        "session_id": session_id,
        "result": ai_reply,
        "msgId": msg_id
    }

def handle_request(data):
    """处理客户端请求"""
    try:
        request = json.loads(data)
        cmd = request.get('cmd')
        
        if cmd == 'setting':
            return handle_setting(request)
        elif cmd == 'chat':
            return handle_chat(request)
        else:
            return {
                "result": "error",
                "error_msg": f"未知命令: {cmd}"
            }
            
    except json.JSONDecodeError as e:
        log(f'❌ JSON解析错误: {e}')
        return {
            "result": "error",
            "error_msg": f"JSON格式错误: {str(e)}"
        }
    except Exception as e:
        log(f'❌ 处理错误: {e}')
        return {
            "result": "error",
            "error_msg": str(e)
        }

def start_server(host='0.0.0.0', port=8080):
    """启动服务器"""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server.bind((host, port))
        server.listen(5)
        
        log('=' * 60)
        log(f'TCP JSON服务器已启动')
        log(f'监听地址: {host}:{port}')
        log(f'支持命令: setting, chat')
        log('=' * 60)
        log('等待客户端连接...\n')
        
        while True:
            client, addr = server.accept()
            log(f'✓ 新连接: {addr[0]}:{addr[1]}')
            
            try:
                # 接收数据（可能需要接收多条消息）
                while True:
                    data = client.recv(4096)
                    
                    if not data:
                        break
                    
                    # 解码接收到的数据
                    request_str = data.decode('utf-8')
                    log(f'[接收] {request_str}')
                    
                    # 处理请求
                    response = handle_request(request_str)
                    
                    # 发送响应
                    response_str = json.dumps(response, ensure_ascii=False)
                    client.sendall(response_str.encode('utf-8'))
                    log(f'[发送] {response_str}\n')
                    
            except Exception as e:
                log(f'❌ 处理连接错误: {e}')
            finally:
                client.close()
                log(f'✗ 连接关闭: {addr[0]}:{addr[1]}\n')
                
    except KeyboardInterrupt:
        log('\n服务器停止 (Ctrl+C)')
    except Exception as e:
        log(f'❌ 服务器错误: {e}')
    finally:
        server.close()
        log('服务器已关闭')

if __name__ == '__main__':
    # 可以通过命令行参数指定端口
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    start_server(port=port)