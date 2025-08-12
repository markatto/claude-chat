# Maintainer: Your Name <your.email@example.com>
pkgname=claude-chat
pkgver=0.1.0
pkgrel=1
pkgdesc="Two-step Claude chat client with conversation continuity"
arch=('any')
url="https://github.com/yourusername/claude-chat"
license=('MIT')
depends=(
    'python>=3.11'
    'python-anthropic'  # AUR
    'python-docopt'
    'python-rich'
    'python-toml'
)
source=("claude_chat.py")
sha256sums=('SKIP')

package() {
    install -Dm755 "${srcdir}/claude_chat.py" "${pkgdir}/usr/bin/claude-chat"
}