defmodule EMLX.CacheTables do
  @moduledoc false

  use GenServer

  @tables [:emlx_native_dispatch_cache, :emlx_dispatch_key_by_id, :emlx_quantized_program_memo]

  def start_link(opts), do: GenServer.start_link(__MODULE__, opts, name: __MODULE__)

  @impl true
  def init(_opts) do
    for table <- @tables, :ets.whereis(table) == :undefined do
      :ets.new(table, [:named_table, :public, :set, read_concurrency: true])
    end

    {:ok, @tables}
  end
end
