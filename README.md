# ComboSight

## Introduction

**ComboSight** is a computer vision platform written in Rust. It provides built-in vision operators and a desktop canvas for building image-processing workflows. You can also ask an optional AI agent to create and run workflows in natural language.

## Features

- Single-executable desktop application
- Cross-platform support
- Native rendering powered by wgpu
- Easy-to-use visual workflow engine with around 100 operators (still growing)
- AI-assisted workflow creation through local or cloud model providers

## Getting Started

### Build and Run

Build and run the desktop application with:

```sh
cargo run --release -p combosight
```

### Build and Run (WebAssembly)

ComboSight also compiles to `wasm32-unknown-unknown` so it can run directly in a browser.

Install the WebAssembly target and `wasm-bindgen-cli`:

```sh
rustup target add wasm32-unknown-unknown

cargo install wasm-bindgen-cli
```

Build the WebAssembly bundle and serve `apps/combosight/web`:

```sh
cargo build --release --target wasm32-unknown-unknown -p combosight

wasm-bindgen --target web --no-typescript --out-dir apps/combosight/web/pkg target/wasm32-unknown-unknown/release/combosight.wasm

python3 -m http.server -d apps/combosight/web 8080
```

Then open <http://localhost:8080> in your browser.

### Create Your First Workflow

Without the agent:

1. Drag the **Random image** and **Gaussian filter** operators from the palette onto the canvas.
2. Connect the **Random image** output to the **Gaussian filter** input.
3. Click **Run** to execute the workflow, then select the **Gaussian filter** node to inspect its output.

With the agent:

1. Open the bottom **Agent** panel (`Ctrl+J` or the bottom panel toggle button in the toolbar) and choose a provider and model.
2. Enter "Blur a random image with a Gaussian filter and run it" and press **Enter**. The agent connects automatically, then builds and runs the workflow for you.

### Open an Existing Workflow

1. Click the **Open** button in the toolbar.
2. Select a `.combosight` file from the `examples` directory, such as `examples/2d-gaussian-blur.combosight`.
3. Click **Run** to execute the workflow.

## Documentation

- **[Sequence Diagrams](docs/diagrams/README.md)** — Visual walkthroughs of host requests, agent turns, and desktop workflow runs.
