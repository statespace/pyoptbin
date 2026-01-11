## 🛠️ Development Setup

This project uses `scikit-build-core` to compile the C++ backend.
To enable **automatic C++ rebuilds** when you import the package in Python, you must install the package in "editable" mode with build isolation disabled.

### Prerequisites
You need a C++ compiler, plus `uv` for package management.

### Installation for Contributors

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/statespace/pyoptbin.git](https://github.com/statespace/pyoptbin.git)
    cd pyoptbin
    ```

2.  **Create a virtual environment and install dev dependencies:**
    This installs `cmake`, `ninja`, and build backends directly into your environment.
    ```bash
    uv pip install -e ".[dev]"
    ```

3.  **Install the package in "Live" Editable Mode:**
    We use `--no-build-isolation` so CMake uses the `ninja` and `python` executables in your local environment (preventing "stale path" errors during rebuilds).
    ```bash
    uv pip install --no-build-isolation -e .
    ```

### 🧪 Running Tests

Once installed, standard pytest commands will automatically check for C++ changes and rebuild if necessary.

```bash
pytest tests/
