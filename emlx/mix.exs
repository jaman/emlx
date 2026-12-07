defmodule EMLX.MixProject do
  use Mix.Project

  @app :emlx
  @version "0.5.0"
  @mlx_version "0.32.0"
  @macos_deployment_target "26.2"

  def project do
    mlx_source = mlx_source_dir()
    cache_dir = cache_dir(mlx_source)
    mlx_dir = Path.join(cache_dir, "install")

    [
      app: @app,
      version: @version,
      description: "MLX bindings and backend for Nx, built against the mlx-x source tree",
      elixir: "~> 1.17",
      elixirc_paths: ["lib"],
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      make_env: fn ->
        %{
          "MLX_DIR" => mlx_dir,
          "MLX_VERSION" => @mlx_version,
          "MLX_VARIANT" => "-x",
          "MLX_SRC_DIR" => mlx_source,
          "MLX_BUILD_DIR" => Path.join(cache_dir, "build"),
          "MLX_INCLUDE_DIR" => Path.join(mlx_dir, "usr/include"),
          "MLX_LIB_DIR" => Path.join(mlx_dir, "usr/lib"),
          "EMLX_CACHE_DIR" => cache_dir,
          "EMLX_VERSION" => @version,
          "EMLX_NIF_VERSION" => to_string(:erlang.system_info(:nif_version)),
          "LIBMLX_ENABLE_DEBUG" => to_string(flag?("LIBMLX_ENABLE_DEBUG")),
          "LIBMLX_ENABLE_JIT" => to_string(flag?("LIBMLX_ENABLE_JIT")),
          "FINE_INCLUDE_DIR" => Fine.include_dir(),
          "MACOSX_DEPLOYMENT_TARGET" => @macos_deployment_target
        }
      end,
      compilers: [:elixir_make] ++ Mix.compilers()
    ]
  end

  def application do
    [
      extra_applications: [:logger, :inets, :ssl, :public_key, :crypto],
      mod: {EMLX.Application, []}
    ]
  end

  defp deps do
    [
      {:elixir_make, "~> 0.6"},
      {:fine, "~> 0.1.6", runtime: false},
      {:nx, "~> 1.0"},
      {:telemetry, "~> 1.0"}
    ]
  end

  defp mlx_source_dir do
    System.get_env("MLX_X_SOURCE", Path.expand("../mlx-x", __DIR__))
  end

  defp cache_dir(mlx_source) do
    source = :crypto.hash(:sha256, mlx_source) |> Base.encode16(case: :lower) |> binary_part(0, 12)
    default = Path.join(:filename.basedir(:user_cache, "mlx-x"), "mlx-#{@mlx_version}-#{source}")
    System.get_env("MLX_X_CACHE", default)
  end

  defp flag?(name) do
    String.downcase(System.get_env(name, "")) in ["1", "true", "on", "yes", "y"]
  end
end
