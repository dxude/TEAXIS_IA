import os
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import uvicorn

app = FastAPI(
    title="TEAxis AI",
    description="Motor de Matching Inteligente usando Busca Vetorial Local"
)

# Utilizando modelo open-source, gratuito e extremamente rápido
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Caminho local onde o FAISS vai salvar os vetores
FAISS_INDEX_PATH = "faiss_teaxis_index"

def carregar_ou_criar_banco():
    if os.path.exists(FAISS_INDEX_PATH):
        return FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    return None

class EspecialistaInput(BaseModel):
    id_profissional: int
    nome: str
    texto_clinico: str

class PacienteInput(BaseModel):
    texto_perfil: str

class MatchResultado(BaseModel):
    id_profissional: int
    nome: str
    contexto_compativel: str

@app.post("/indexar-profissional", summary="Cadastra/Atualiza o vetor de um especialista")
async def indexar_profissional(dados: EspecialistaInput):
    banco_vetorial = carregar_ou_criar_banco()
    
    doc = Document(
        page_content=dados.texto_clinico,
        metadata={"id": dados.id_profissional, "nome": dados.nome}
    )
    
    if banco_vetorial is None:
        banco_vetorial = FAISS.from_documents([doc], embeddings)
    else:
        banco_vetorial.add_documents([doc])
    
    banco_vetorial.save_local(FAISS_INDEX_PATH)
    return {"status": "sucesso", "mensagem": f"Profissional '{dados.nome}' indexado com sucesso."}

@app.post("/buscar-match", response_model=List[MatchResultado], summary="Busca os melhores matches")
async def buscar_match(dados: PacienteInput):
    banco_vetorial = carregar_ou_criar_banco()
    
    if banco_vetorial is None:
        raise HTTPException(status_code=400, detail="Banco vazio.")
    
    # Trazendo os 2 melhores matches para teste
    resultados = banco_vetorial.similarity_search(dados.texto_perfil, k=2)
    
    resposta = []
    for doc in resultados:
        resposta.append(
            MatchResultado(
                id_profissional=doc.metadata["id"],
                nome=doc.metadata["nome"],
                contexto_compativel=doc.page_content
            )
        )
    return resposta

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)