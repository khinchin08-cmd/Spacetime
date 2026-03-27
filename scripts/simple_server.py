#!/usr/bin/env python3
"""
最简单的方法：启动 HTTP 服务器
"""

import http.server
import socketserver
import sys

PORT = 8080

if len(sys.argv) > 1:
    try:
        PORT = int(sys.argv[1])
    except ValueError:
        pass

print(f"启动 HTTP 服务器，端口: {PORT}")
print(f"请在浏览器中访问: http://localhost:{PORT}/web/index.html")
print("按 Ctrl+C 停止服务器")
print()

Handler = http.server.SimpleHTTPRequestHandler

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"服务器已启动，正在监听端口 {PORT}...")

    try:
        import webbrowser
        webbrowser.open(f"http://localhost:{PORT}/web/index.html")
        print("已自动打开浏览器")
    except:
        print("无法自动打开浏览器，请手动访问上述地址")

    print()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")