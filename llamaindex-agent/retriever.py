import datasets

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

from smolagents import Tool


class GuestInfoRetrieverTool(Tool):

    name = "guest_info_retriever"

    description = (
        "Retrieves detailed information about gala guests "
        "based on their name or relation."
    )

    inputs = {
        "query": {
            "type": "string",
            "description": (
                "The name or relation of the guest "
                "you want information about."
            )
        }
    }

    output_type = "string"

    def __init__(self, docs):

        super().__init__()

        self.retriever = BM25Retriever.from_documents(docs)

        self.retriever.k = 1

    def forward(self, query: str):

        results = self.retriever.invoke(query)

        if results:

            return "\n\n".join(
                [doc.page_content for doc in results[:3]]
            )

        return "No matching guest information found."



def load_guest_dataset():

    print("\nLoading Hugging Face Guest Dataset...")

    guest_dataset = datasets.load_dataset(
        "agents-course/unit3-invitees",
        split="train"
    )

    print(f"Guest records loaded: {len(guest_dataset)}")

    docs = [

        Document(
            page_content="\n".join([
                f"Name: {guest['name']}",
                f"Relation: {guest['relation']}",
                f"Description: {guest['description']}",
                f"Email: {guest['email']}"
            ]),

            metadata={
                "name": guest["name"]
            }
        )

        for guest in guest_dataset
    ]

    print(f"Documents created: {len(docs)}")

    return GuestInfoRetrieverTool(docs)


if __name__ == "__main__":

    print("\n========== GUEST RETRIEVER TEST ==========")

    guest_info_tool = load_guest_dataset()

    queries = [
        "Lady Ada Lovelace",
        "Dr. Nikola Tesla",
        "Who is interested in radioactivity?"
    ]

    for query in queries:

        print("\n" + "=" * 55)
        print(f"QUERY: {query}")
        print("=" * 55)

        result = guest_info_tool.forward(query)

        print("\nRETRIEVED INFORMATION:")
        print(result)

    print("\n========== RETRIEVER TEST COMPLETED ==========")