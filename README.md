# GPT-2 do zero em português

Comparação entre dois modelos GPT-2 treinados do zero em introduções de trabalhos acadêmicos da UFCG. A variante substitui o bloco feed-forward original com GELU por SwiGLU e tem 688 parâmetros a menos.

[Notebook](atividade_solucao_121210320.ipynb) · [Artigo em PDF](relatorio/relatorio.pdf) · [Configurações e logs](resultados/)

## Comparação

Com a mesma semente e 367.853.568 tokens de treino por modelo, a perda de validação foi de **3,7048 com GELU** e **3,6864 com SwiGLU**. Os dois melhores checkpoints correspondem ao passo 44.904 (época 13,40). [Resultados completos](resultados/comparacao/)

| Checkpoint no Drive | SHA-256 |
|---|---|
| [Vanilla](https://drive.google.com/file/d/1ENfqeMwK2OWkryVtGU02CJyzQE-qk0fJ/view?usp=sharing) | `672ef3339e7d0f9a998004163a02fffc877166b7d6a8eca0e645091d7bc6528b` |
| [SwiGLU](https://drive.google.com/file/d/1-GNCvmawh4hNdMOOWZb2WoAn_NL8rKFa/view?usp=sharing) | `b6a4d7c19150fe1f85a4ef5d6fb5ef044d2a49e18a531f0330c4e38a29a6a957` |

> O Codex auxiliou na geração e revisão do código, na análise dos resultados e na redação do artigo.
