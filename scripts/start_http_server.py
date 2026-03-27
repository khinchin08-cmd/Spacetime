"""
启动本地 HTTP 服务器，用于 Cesium 3D 可视化

由于浏览器安全限制，直接双击打开 HTML 文件可能无法加载本地 CZML 数据。
使用此脚本启动一个简单的 HTTP 服务器，通过 http://localhost:8000 访问。

使用方法：
    python scripts/start_http_server.py
"""

import http.server
import socketserver
import sys
import os
from pathlib import Path

def main(port=8000):
    """启动 HTTP 服务器。"""

    # 设置端口
    PORT = port

    # 切换到项目根目录
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)

    print("=" * 60)
    print("星地网络覆盖分析系统 - 本地 HTTP 服务器")
    print("=" * 60)
    print()
    print("启动本地 HTTP 服务器...")
    print(f"服务器地址: http://localhost:{PORT}")
    print(f"项目根目录: {project_root}")
    print()
    print("重要文件:")
    print(f"  - 3D 可视化页面: http://localhost:{PORT}/web/index.html")
    print(f"  - CZML 数据文件: data/satellite_coverage.czml")
    print()
    print("按 Ctrl+C 停止服务器")
    print()

    try:
        # 创建 HTTP 请求处理器，允许 CORS
        class CesiumHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
            def end_headers(self):
                # 添加 CORS 头部，允许跨域访问
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                self.send_header('Access-Control-Allow-Headers', 'Content-Type')
                super().end_headers()

            def do_OPTIONS(self):
                # 处理预检请求
                self.send_response(200, "OK")
                self.end_headers()

        # 启动服务器
        with socketserver.TCPServer(("", PORT), CesiumHTTPRequestHandler) as httpd:
            print(f"服务器已启动，请在浏览器中访问: http://localhost:{PORT}/web/index.html")
            print()

            # 尝试打开浏览器
            try:
                import webbrowser
                webbrowser.open(f"http://localhost:{PORT}/web/index.html")
                print("已尝试在默认浏览器中打开页面...")
            except:
                print("无法自动打开浏览器，请手动访问上述地址")

            print()
            print("服务器日志:")
            print("-" * 40)

            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\n\n服务器已停止")
                sys.exit(0)

    except OSError as e:
        if e.errno == 10048:  # 端口被占用
            print(f"错误: 端口 {PORT} 已被占用，请尝试以下方法:")
            print(f"  1. 使用其他端口: python scripts/start_http_server.py 8080")
            print(f"  2. 停止占用端口 {PORT} 的其他程序")
        else:
            print(f"错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # 检查是否提供了自定义端口
    if len(sys.argv) > 1:
        try:
            PORT = int(sys.argv[1])
            print(f"使用自定义端口: {PORT}")
        except ValueError:
            print(f"错误: 无效的端口号 '{sys.argv[1]}'，使用默认端口 8000")
            PORT = 8000
    else:
        PORT = 8000

    main(PORT)