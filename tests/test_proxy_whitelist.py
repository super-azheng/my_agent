import proxy


def test_npm_allowed():
    assert proxy.allowed("registry.npmjs.org")
    assert proxy.allowed("registry.npmmirror.com")


def test_pip_allowed():
    assert proxy.allowed("pypi.org")
    assert proxy.allowed("files.pythonhosted.org")
    assert proxy.allowed("pypi.tuna.tsinghua.edu.cn")


def test_git_allowed():
    assert proxy.allowed("github.com")
    assert proxy.allowed("api.github.com")
    assert proxy.allowed("codeload.github.com")
    assert proxy.allowed("objects.githubusercontent.com")
    assert proxy.allowed("gitee.com")


def test_others_blocked():
    assert not proxy.allowed("example.com")
    assert not proxy.allowed("google.com")
    assert not proxy.allowed("evil-pypi.org.attacker.com")
    assert not proxy.allowed("")
    assert not proxy.allowed(None)
