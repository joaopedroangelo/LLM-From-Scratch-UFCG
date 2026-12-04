# GPT-2 do zero em português

O [notebook da solução](atividade_solucao_121210320.ipynb) segue o [roteiro da disciplina](guide/atividade_base_original.ipynb) e a implementação de [Sebastian Raschka](guide/base-sebastian/).

- **Semana 1** — BPE de 16 mil tokens, GPT-2 vanilla e métricas em `val.txt`.
- **Semana 2** — cinco estratégias de geração nos três prompts oficiais e implementação do SwiGLU.
- **Semana 3** — treino do SwiGLU e comparação com o vanilla.

As três semanas usam o mesmo limite de geração (`LIMITE_TOKENS_GERACAO = 100`). O prompt fica fora da contagem. A geração pode terminar antes se o modelo emitir o token de fim de documento.

## Executar no Colab

1. Coloque `corpus_ufcg_introducoes_alunos.zip` em **Meu Drive → Colab Notebooks** e selecione uma GPU.
2. Confira os caminhos e os limites na seção **1. Instalação e configuração**. Os resultados ficam em `Colab Notebooks/Atividade1_UFCG`.
3. Clique em **Executar tudo**. A última célula chama `executar_atividade()`. Repita a chamada para retomar uma sessão interrompida ou visualizar rodadas concluídas.

Para executar uma etapa em outra sessão, carregue as definições até a penúltima célula e rode `instalar_dependencias()`.

| Chamada | Resultado |
|---|---|
| `executar_experimento("vanilla")` | Treina ou retoma o vanilla. |
| `executar_semana3()` | Recupera a referência vanilla, treina ou retoma o SwiGLU e compara as rodadas. |
| `gerar_com_checkpoint("vanilla", "Este trabalho tem como objetivo")` | Gera com o checkpoint selecionado. |
| `gerar_com_checkpoint("modificado", "Nos últimos anos,", epoca=3)` | Gera com os pesos do SwiGLU ao fim da terceira época. |

## Loop de Treino

- **Geração por época** — antes do treino e após cada época completa, o modelo continua “Este trabalho tem como objetivo” com até 100 tokens por decodificação gulosa. O notebook exibe o texto abaixo das métricas e salva `geracoes_por_epoca.csv` em cada rodada. Ao reabrir uma rodada anterior, ele recupera os exemplos ausentes sem repetir o treino.
- **Horizonte experimental** — 3 a 12 épocas. O warmup linear e o decaimento cosseno usam o teto de 12 desde o primeiro passo.
- **Parada** — cinco validações por época. Após a terceira época, três avaliações consecutivas sem queda acumulada de pelo menos 0,001 em relação à última melhora significativa encerram a rodada. A primeira parada possível ocorre perto da época 3,6.
- **Seleção** — cada novo mínimo de loss após o início do treino atualiza `checkpoint_melhor.pt`, inclusive quando a redução é menor que 0,001.
- **Retomada** — `checkpoint.pt` registra o progresso a cada 500 passos e a cada validação. Cada época completa também gera `checkpoint_epoca_NNN.pt`.

As pastas experimentais são `semana1_vanilla_exp_3a12/` e `modificado_exp_3a12/`. Em cada uma, `metricas.csv` registra a evolução da paciência. Em `resumo.json`, `epoca` e `motivo_parada` indicam quando e por que a rodada terminou. `epoca_selecionada` e `passo_checkpoint` identificam os pesos de menor loss.

### Reabrir rodadas de orçamento fixo

Defina `EARLY_STOPPING = False` e escolha `NUM_EPOCAS`. O valor 2 recupera as pastas anteriores de duas épocas. Para a primeira rodada de uma época em **Meu Drive → Atividade1_UFCG**, use `NUM_EPOCAS = 1` e `PASTA_PROJETO_NO_DRIVE = "Atividade1_UFCG"`.

## Comparação da semana 3

No experimento, a referência é o fim da época 3. Os melhores checkpoints individuais podem refletir orçamentos diferentes. A pasta `comparacao_vanilla/` da variante reúne os resultados.

| Arquivo | Conteúdo |
|---|---|
| `curvas_validacao.png` | Loss de treino, loss de validação e perplexidade até a parada de cada modelo. |
| `metricas_por_epoca.csv` | Tokens, losses, perplexidade e BPB nas épocas completas em comum. |
| `melhores_checkpoints.csv` | Melhor época, métricas, SHA-256, tokens consumidos e motivo da parada. |
| `custo_por_modelo.csv` | Dispositivo, parâmetros, tokens/s, memória de pico e tempo de parede. |
| `geracoes_por_modelo.csv` | Três prompts por modelo com o mesmo orçamento, geração gulosa e limite de 100 tokens novos. |
