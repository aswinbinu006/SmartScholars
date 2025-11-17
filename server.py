#!/usr/bin/env python3
"""
Simple HTTP Server for SmartScholars Website
Run this to serve the HTML file on localhost
"""

import http.server
import socketserver
import webbrowser
import os
from pathlib import Path

# Configuration
PORT = 8000
HOST = 'localhost'

class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # Add headers to prevent caching during development
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

def main():
    # Change to the directory containing the HTML file
    os.chdir(Path(__file__).parent)
    
    # Create server
    with socketserver.TCPServer((HOST, PORT), CustomHTTPRequestHandler) as httpd:
        url = f"http://{HOST}:{PORT}/index.html"
        
        print("=" * 60)
        print("🎓 SmartScholars Local Server")
        print("=" * 60)
        print(f"Server running at: {url}")
        print(f"Host: {HOST}")
        print(f"Port: {PORT}")
        print("=" * 60)
        print("Press Ctrl+C to stop the server")
        print("=" * 60)
        
        # Try to open browser automatically
        try:
            webbrowser.open(url)
            print("✅ Browser opened automatically")
        except Exception as e:
            print(f"⚠️  Could not open browser automatically: {e}")
            print(f"Please manually open: {url}")
        
        print("\n🚀 Server is ready! Serving SmartScholars website...")
        
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\n🛑 Server stopped by user")
            print("Thank you for using SmartScholars!")

if __name__ == "__main__":
    main()